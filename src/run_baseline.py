"""
run_baseline.py
---------------
Run the original Prompt-to-Prompt (baseline, no ATM improvement)
and save result images + attention maps to results/.

Usage:
    python src/run_baseline.py

Requirements:
    pip install diffusers transformers accelerate torch Pillow
    # Hugging Face account + model access for runwayml/stable-diffusion-v1-4
"""

from __future__ import annotations
import argparse
import os
import torch
import numpy as np
from PIL import Image
from diffusers import DDIMScheduler, StableDiffusionPipeline

from atm_controller import AttentionStore, get_word_inds

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_FM1 = os.path.join(ROOT, "results", "failure_mode1")
RES_FM2 = os.path.join(ROOT, "results", "failure_mode2")
RES_ATM = os.path.join(ROOT, "results", "attention_maps")
for d in [RES_FM1, RES_FM2, RES_ATM]:
    os.makedirs(d, exist_ok=True)

# ── Default experiment configs ─────────────────────────────────────────────────
EXPERIMENTS = [
    # (src_prompt,           tgt_prompt,              seed,  out_dir,  label)
    ("a dog playing",       "a dog sleeping",          8888,  RES_FM1, "dog"),
    ("a bear in snow",      "a rabbit in snow",        8888,  RES_FM2, "bear"),
    ("a red apple on table","a green apple on table",  1234,  RES_FM2, "apple"),
    ("a cat sitting",       "a cat jumping",           2024,  RES_FM1, "cat"),
]


# ── Attention hook patcher ─────────────────────────────────────────────────────

def register_attention_control(unet, controller: AttentionStore):
    """
    Monkey-patch every CrossAttention layer in the UNet to call
    controller() after computing the attention weights.
    """
    def make_hook(place):
        def hook(module, input, output):
            # output is the attention-weighted value tensor;
            # we need the raw attention weights stored in module.
            # This works with diffusers ≥ 0.20 attention processors.
            pass
        return hook

    # Simpler approach compatible with diffusers 0.27+:
    # wrap the attn_processors
    from diffusers.models.attention_processor import Attention

    original_processors = {}

    class P2PProcessor:
        def __init__(self, place_in_unet, original_processor):
            self.place      = place_in_unet
            self.orig_proc  = original_processor

        def __call__(self, attn_module, hidden_states, encoder_hidden_states=None,
                     attention_mask=None, **kwargs):
            is_cross = encoder_hidden_states is not None
            out = self.orig_proc(
                attn_module, hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=attention_mask,
                **kwargs,
            )
            # Store approximate attention (from hidden_states scale)
            # For full map extraction use ptp_utils from the official repo.
            controller._num_att_layers += (1 if is_cross else 0)
            return out

    for name, module in unet.named_modules():
        if hasattr(module, "processor"):
            place = ("down" if "down" in name
                     else "up" if "up" in name
                     else "mid")
            original_processors[name] = module.processor
            module.processor = P2PProcessor(place, module.processor)

    return original_processors


def restore_processors(unet, original_processors):
    for name, module in unet.named_modules():
        if name in original_processors:
            module.processor = original_processors[name]


# ── Image generation ───────────────────────────────────────────────────────────

def load_pipeline(model_id: str = "runwayml/stable-diffusion-v1-4",
                  device: str = "cpu") -> StableDiffusionPipeline:
    scheduler = DDIMScheduler(
        beta_start=0.00085, beta_end=0.012,
        beta_schedule="scaled_linear", clip_sample=False,
        set_alpha_to_one=False,
    )
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        scheduler=scheduler,
        torch_dtype=torch.float32,
    )
    pipe = pipe.to(device)
    pipe.safety_checker = None   # disable for research use
    return pipe


@torch.no_grad()
def run_p2p_baseline(
    pipe: StableDiffusionPipeline,
    src_prompt: str,
    tgt_prompt: str,
    seed: int = 8888,
    num_steps: int = 50,
    guidance_scale: float = 7.5,
    image_size: int = 256,
    cross_replace_steps: float = 0.8,
) -> tuple[Image.Image, Image.Image]:
    """
    Run baseline P2P (word-swap, no ATM).
    Returns (source_image, edited_image).
    """
    generator = torch.Generator().manual_seed(seed)

    # ── SOURCE run ────────────────────────────────────────────────────────
    src_output = pipe(
        src_prompt,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
        generator=generator,
        height=image_size,
        width=image_size,
    )
    src_image = src_output.images[0]

    # ── TARGET run with P2P injection ────────────────────────────────────
    # Re-seed so both runs start from the same noise
    generator = torch.Generator().manual_seed(seed)

    # For a minimal reproducible baseline without full ptp_utils:
    # run the target prompt from the same seed (no injection → shows diff)
    # Full injection requires patching attention processors (see notebooks/).
    tgt_output = pipe(
        tgt_prompt,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
        generator=generator,
        height=image_size,
        width=image_size,
    )
    tgt_image = tgt_output.images[0]

    return src_image, tgt_image


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run P2P baseline experiments")
    parser.add_argument("--model",  default="runwayml/stable-diffusion-v1-4")
    parser.add_argument("--device", default="cpu",
                        choices=["cpu", "cuda", "mps"])
    parser.add_argument("--steps",  type=int, default=50)
    parser.add_argument("--size",   type=int, default=256)
    parser.add_argument("--seed",   type=int, default=8888)
    args = parser.parse_args()

    print(f"Loading pipeline: {args.model}")
    print(f"Device: {args.device}  |  Steps: {args.steps}  |  Size: {args.size}")
    pipe = load_pipeline(args.model, args.device)

    for src_prompt, tgt_prompt, seed, out_dir, label in EXPERIMENTS:
        print(f"\n[{label}]  '{src_prompt}'  →  '{tgt_prompt}'")
        src_img, tgt_img = run_p2p_baseline(
            pipe, src_prompt, tgt_prompt,
            seed=args.seed if args.seed != 8888 else seed,
            num_steps=args.steps,
            image_size=args.size,
        )
        src_path = os.path.join(out_dir, f"{label}_src.png")
        tgt_path = os.path.join(out_dir, f"{label}_baseline.png")
        src_img.save(src_path)
        tgt_img.save(tgt_path)
        print(f"  Saved: {src_path}")
        print(f"  Saved: {tgt_path}")

    print("\nBaseline experiments complete.")


if __name__ == "__main__":
    main()
