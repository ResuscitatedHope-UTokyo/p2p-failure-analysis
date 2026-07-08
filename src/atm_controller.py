"""
atm_controller.py
-----------------
Attention-Threshold Masking (ATM) controller for Prompt-to-Prompt.

ATM is the improvement proposed in our Visual Media report (Du Shuai, 2026).
It addresses Failure Mode 2 (attention bleed) by deriving a binary spatial
mask from the cross-attention map of the edited token, and restricting
P2P injection to the masked region only.

Usage:
    from src.atm_controller import ATMController, get_word_inds
    controller = ATMController(
        prompts=["a bear in snow", "a rabbit in snow"],
        edited_word="bear",
        tau_mask=0.30,
        num_steps=50,
    )
"""

from __future__ import annotations
import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional


# ── Utility ────────────────────────────────────────────────────────────────────

def get_word_inds(text: str, word: str, tokenizer) -> list[int]:
    """Return the token indices of `word` inside `text`."""
    tokens = tokenizer.encode(text)
    words  = tokenizer.tokenize(text)
    inds   = [i + 1 for i, w in enumerate(words)
              if word.lower() in w.lower()]   # +1 for BOS token
    return inds


def _normalise(tensor: torch.Tensor) -> torch.Tensor:
    mn = tensor.min(); mx = tensor.max()
    return (tensor - mn) / (mx - mn + 1e-8)


# ── Base attention store (mirrors ptp_utils.AttentionStore) ──────────────────

class AttentionStore:
    """
    Registers forward hooks on every cross-attention layer of a UNet
    and accumulates the attention maps across diffusion steps.
    """

    def __init__(self):
        self.step_store: dict[str, list[torch.Tensor]] = {}
        self.attention_store: dict[str, list[torch.Tensor]] = {}
        self._num_att_layers = 0
        self._cur_att_layer  = 0
        self._cur_step       = 0

    # ── hook entry point called by the patched attention layer ──────────────

    def __call__(
        self,
        attn: torch.Tensor,   # (batch, heads, HW, seq_len)
        is_cross: bool,
        place_in_unet: str,   # "down" | "mid" | "up"
    ) -> torch.Tensor:
        if is_cross:
            key = f"{place_in_unet}_cross"
            if key not in self.step_store:
                self.step_store[key] = []
            # average over heads, keep spatial and token dims
            self.step_store[key].append(attn.mean(1).detach().cpu())

        self._cur_att_layer += 1
        if self._cur_att_layer == self._num_att_layers:
            self._cur_att_layer = 0
            self._between_steps()
        return attn

    def _between_steps(self):
        """Called once per diffusion step; move step_store → attention_store."""
        for key, maps in self.step_store.items():
            if key not in self.attention_store:
                self.attention_store[key] = []
            self.attention_store[key].extend(maps)
        self.step_store = {}

    def get_average_attention(self) -> dict[str, torch.Tensor]:
        """Average attention maps over all accumulated steps."""
        return {k: torch.stack(v, dim=0).mean(0)
                for k, v in self.attention_store.items()}

    def reset(self):
        self.step_store      = {}
        self.attention_store = {}
        self._cur_att_layer  = 0
        self._cur_step       = 0


# ── ATM Controller ─────────────────────────────────────────────────────────────

class ATMController(AttentionStore):
    """
    Extends AttentionStore with:
      1. P2P cross-attention injection (word-swap mode).
      2. ATM: restrict injection to a binary mask derived from the
         source attention map of the edited token.

    Parameters
    ----------
    prompts : list[str]
        [source_prompt, target_prompt]
    edited_word : str
        The word being replaced (e.g. "bear" in "bear → rabbit").
    tau_mask : float
        Threshold for ATM binary mask (default 0.30, tuned by grid search).
    num_steps : int
        Total DDIM denoising steps.
    inject_steps : int | None
        Number of steps to apply injection.  None → all steps.
    cross_replace_steps : float
        Fraction of steps to inject cross-attention maps (0.0–1.0).
    """

    def __init__(
        self,
        prompts: list[str],
        edited_word: str,
        tau_mask: float = 0.30,
        num_steps: int = 50,
        inject_steps: Optional[int] = None,
        cross_replace_steps: float = 0.8,
        tokenizer=None,
    ):
        super().__init__()
        assert len(prompts) == 2, "Provide exactly [source_prompt, target_prompt]."
        self.prompts            = prompts
        self.edited_word        = edited_word
        self.tau_mask           = tau_mask
        self.num_steps          = num_steps
        self.inject_steps       = inject_steps if inject_steps is not None \
                                  else int(cross_replace_steps * num_steps)
        self.tokenizer          = tokenizer

        # Will be computed after the first pass (source run)
        self._source_maps: Optional[dict[str, torch.Tensor]] = None
        self._atm_mask:    Optional[torch.Tensor] = None
        self._source_done  = False

    # ── mask computation ───────────────────────────────────────────────────

    def compute_atm_mask(
        self,
        token_idx: int,
        spatial_size: int = 16,
    ) -> torch.Tensor:
        """
        Derive binary ATM mask from the averaged cross-attention map
        of the edited token (token_idx) over all stored steps.

        Returns a float mask of shape (spatial_size, spatial_size).
        """
        avg = self.get_average_attention()

        # Collect maps that match the target spatial resolution
        maps = []
        for key, m in avg.items():
            # m: (batch*2, HW, seq_len)  — take source (first half, index 0)
            hw = m.shape[1]
            h  = w = int(hw ** 0.5)
            if h == spatial_size:
                maps.append(m[0].reshape(h, w, -1)[..., token_idx])

        if not maps:
            # Fall back: take all maps and resize
            for key, m in avg.items():
                hw = m.shape[1]
                h  = w = int(hw ** 0.5)
                tok_map = m[0].reshape(h, w, -1)[..., token_idx]
                resized = F.interpolate(
                    tok_map.unsqueeze(0).unsqueeze(0),
                    size=(spatial_size, spatial_size),
                    mode="bilinear", align_corners=False
                ).squeeze()
                maps.append(resized)

        mean_map   = torch.stack(maps).mean(0)          # (H, W)
        norm_map   = _normalise(mean_map)
        binary_mask = (norm_map > self.tau_mask).float()
        return binary_mask

    def get_upsampled_mask(
        self,
        token_idx: int,
        target_size: int = 512,
        spatial_size: int = 16,
    ) -> torch.Tensor:
        """Return the ATM mask upsampled to `target_size`."""
        mask = self.compute_atm_mask(token_idx, spatial_size)
        mask_hr = F.interpolate(
            mask.unsqueeze(0).unsqueeze(0),
            size=(target_size, target_size),
            mode="bilinear", align_corners=False,
        ).squeeze()
        return mask_hr

    # ── P2P injection with ATM ─────────────────────────────────────────────

    def __call__(
        self,
        attn: torch.Tensor,
        is_cross: bool,
        place_in_unet: str,
    ) -> torch.Tensor:
        """
        Called at every attention layer during the TARGET denoising pass.
        Injects source maps inside the ATM mask; keeps target maps outside.
        """
        # Always store maps
        super().__call__(attn, is_cross, place_in_unet)

        if not is_cross or self._source_maps is None:
            return attn

        key = f"{place_in_unet}_cross"
        if key not in self._source_maps:
            return attn

        src_maps = self._source_maps[key]
        if not src_maps:
            return attn

        # Get the most-recent source map for this step
        src_map = src_maps[self._cur_step % len(src_maps)]  # (B, HW, seq)
        B, HW, seq = attn.shape
        h = w = int(HW ** 0.5)

        if self._cur_step < self.inject_steps:
            if self._atm_mask is not None:
                # Resize mask to current spatial resolution
                mask = F.interpolate(
                    self._atm_mask.unsqueeze(0).unsqueeze(0),
                    size=(h, w),
                    mode="bilinear", align_corners=False,
                ).squeeze().reshape(HW, 1)             # (HW, 1)
                mask = mask.to(attn.device)
                src  = src_map.to(attn.device)
                # Blend: inside mask → source; outside → target
                attn = mask * src + (1.0 - mask) * attn
            else:
                # Vanilla P2P injection (no mask)
                attn = src_map.to(attn.device)

        self._cur_step += 1
        return attn

    def set_source_maps(self, source_maps: dict[str, list[torch.Tensor]]):
        """Call this after the SOURCE run to pass its attention maps."""
        self._source_maps = source_maps
        self._source_done = True

    def set_atm_mask(self, mask: torch.Tensor):
        """Set the pre-computed ATM mask (shape: H×W float)."""
        self._atm_mask = mask

    def reset(self):
        super().reset()
        self._cur_step    = 0
        self._source_done = False
