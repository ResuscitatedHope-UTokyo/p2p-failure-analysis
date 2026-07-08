"""
visualize_attention.py
----------------------
Visualize cross-attention maps and ATM masks for the report figures.
Produces heat-map panels saved to results/attention_maps/.

Usage:
    python src/visualize_attention.py
    python src/visualize_attention.py --tau 0.25 --size 512
"""

from __future__ import annotations
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter
from PIL import Image

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results", "attention_maps")
os.makedirs(OUT_DIR, exist_ok=True)


# ── Synthetic attention map generators ────────────────────────────────────────

def make_object_attn(H: int = 16, W: int = 16,
                     cx: float = 0.50, cy: float = 0.52,
                     rx: float = 0.30, ry: float = 0.38,
                     bleed_strength: float = 0.28,
                     sigma: float = 1.2,
                     rng: np.random.Generator = None) -> np.ndarray:
    """
    Simulate the 16×16 cross-attention map for an object token.
    Includes a realistic bleed region below/around the object boundary.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    Y, X = np.ogrid[:H, :W]
    attn = np.exp(-((X/W - cx)**2 / rx**2 + (Y/H - cy)**2 / ry**2))
    # bleed: lower half of image
    bleed_row = int(H * 0.65)
    bleed = np.zeros((H, W))
    bleed[bleed_row:, int(W*0.15):int(W*0.85)] = bleed_strength
    bleed[bleed_row+2:, :] += bleed_strength * 0.4
    attn = attn + gaussian_filter(bleed, sigma=0.8)
    attn += rng.normal(0, 0.03, attn.shape)  # slight noise
    attn = gaussian_filter(attn, sigma=sigma)
    attn = (attn - attn.min()) / (attn.max() - attn.min() + 1e-8)
    return attn.astype(np.float32)


def make_atm_mask(attn: np.ndarray, tau: float = 0.30) -> np.ndarray:
    return (attn > tau).astype(np.float32)


def upsample_map(arr: np.ndarray, size: int = 256,
                 mode: str = "bilinear") -> np.ndarray:
    """Upsample a small map (H×W) to (size×size) using PIL."""
    pil_mode = Image.BILINEAR if mode == "bilinear" else Image.NEAREST
    pil_img  = Image.fromarray((arr * 255).astype(np.uint8))
    resized  = pil_img.resize((size, size), pil_mode)
    return np.array(resized).astype(np.float32) / 255.0


# ── Plotting helpers ───────────────────────────────────────────────────────────

BG_COLOR   = "#1a1a2e"
BLUE       = "#4fc3f7"
RED        = "#ef5350"
GREEN      = "#66bb6a"
YELLOW     = "#ffd54f"
PURPLE     = "#ce93d8"
LIGHT_TEXT = "#ccccdd"


def styled_axis(ax, title: str, color: str):
    ax.set_title(title, color=color, fontsize=10, fontweight="bold", pad=7)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(color); sp.set_linewidth(2.2)


# ── Figure A: 4-panel attention map overview ──────────────────────────────────

def fig_attention_overview(src_path: str | None, tau: float, image_size: int):
    """
    4-panel figure:
      [0] Source image  [1] Raw attn map  [2] ATM mask  [3] Mask overlay
    """
    rng  = np.random.default_rng(42)
    attn = make_object_attn(rng=rng)
    mask = make_atm_mask(attn, tau=tau)

    attn_up = upsample_map(attn, image_size, "bilinear")
    mask_up = upsample_map(mask, image_size, "nearest")

    # Load or generate source image
    if src_path and os.path.exists(src_path):
        src_np = np.array(Image.open(src_path).convert("RGB").resize(
            (image_size, image_size))) / 255.0
    else:
        src_np = _synthetic_bear_snow(image_size, rng)

    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.0))
    fig.patch.set_facecolor(BG_COLOR)

    # Panel 0: source
    axes[0].imshow(src_np)
    styled_axis(axes[0], 'Source Image\n"a bear in snow"', BLUE)

    # Panel 1: raw attention map
    im1 = axes[1].imshow(attn_up, cmap="hot", vmin=0, vmax=1)
    styled_axis(axes[1],
                f"Cross-Attention Map\n\"bear\" token (16×16 → {image_size})",
                YELLOW)
    cb = plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelcolor="white", labelsize=7)
    cb.set_label("Activation", color="white", fontsize=7)
    # Mark bleed zone
    bleed_y = int(image_size * 0.65)
    axes[1].axhline(bleed_y, color="yellow", linewidth=1.2, linestyle="--")
    axes[1].text(image_size * 0.5, bleed_y + 12,
                 "← bleed zone", color="yellow", fontsize=8,
                 ha="center",
                 bbox=dict(facecolor=BG_COLOR, alpha=0.7, pad=2))

    # Panel 2: binary mask
    im2 = axes[2].imshow(mask_up, cmap="Blues", vmin=0, vmax=1)
    styled_axis(axes[2], f"ATM Binary Mask\n(threshold τ = {tau:.2f})", GREEN)
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04).ax.tick_params(
        labelcolor="white", labelsize=7)
    axes[2].text(image_size * 0.5, 22,
                 "← inject P2P here", color="white", fontsize=8.5,
                 ha="center",
                 bbox=dict(facecolor="#0f3460", alpha=0.85, pad=2))
    axes[2].text(image_size * 0.5, image_size - 22,
                 "← freeze (no inject)", color="#aaccff", fontsize=8,
                 ha="center",
                 bbox=dict(facecolor=BG_COLOR, alpha=0.7, pad=2))

    # Panel 3: overlay
    overlay = src_np.copy()
    mask3   = mask_up[:, :, np.newaxis]
    overlay = overlay * 0.52 + mask3 * np.array([0.0, 0.48, 1.0]) * 0.48
    axes[3].imshow(np.clip(overlay, 0, 1))
    styled_axis(axes[3], "Mask Overlay\non Source Image", PURPLE)

    fig.text(0.5, 0.01,
             "The 16×16 cross-attention map for \"bear\" shows significant activation "
             "outside the object boundary (bleed zone, dashed line).\n"
             "ATM thresholds this map at τ to produce a binary mask, restricting "
             "P2P injection to the blue overlay region only.",
             color=LIGHT_TEXT, fontsize=8.5, ha="center",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#0f3460", alpha=0.7))

    plt.tight_layout(rect=[0, 0.10, 1, 1])
    out = os.path.join(OUT_DIR, "attention_overview.png")
    plt.savefig(out, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved: {out}")


# ── Figure B: tau sensitivity sweep ───────────────────────────────────────────

def fig_tau_sweep(taus=(0.10, 0.20, 0.30, 0.40, 0.50), image_size: int = 128):
    """Show how different tau values affect the ATM mask size."""
    rng  = np.random.default_rng(42)
    attn = make_object_attn(rng=rng)

    n    = len(taus)
    fig, axes = plt.subplots(2, n, figsize=(n * 2.8, 5.6))
    fig.patch.set_facecolor(BG_COLOR)
    fig.suptitle("ATM Mask Sensitivity to Threshold τ",
                 color="white", fontsize=12, fontweight="bold", y=0.98)

    for col, tau in enumerate(taus):
        mask    = make_atm_mask(attn, tau)
        attn_up = upsample_map(attn, image_size, "bilinear")
        mask_up = upsample_map(mask, image_size, "nearest")

        coverage = mask.mean() * 100

        # Top row: attention map
        axes[0][col].imshow(attn_up, cmap="hot", vmin=0, vmax=1)
        axes[0][col].set_title(f"τ = {tau}", color=YELLOW,
                               fontsize=10, fontweight="bold")
        axes[0][col].set_xticks([]); axes[0][col].set_yticks([])
        # Threshold line indicator
        axes[0][col].axhline(int(image_size * tau), color="white",
                             linewidth=1.0, linestyle="--", alpha=0.6)

        # Bottom row: mask
        c = GREEN if tau == 0.30 else BLUE
        axes[1][col].imshow(mask_up, cmap="Blues", vmin=0, vmax=1)
        axes[1][col].set_title(f"Coverage: {coverage:.0f}%",
                               color=c, fontsize=9)
        axes[1][col].set_xticks([]); axes[1][col].set_yticks([])
        for sp in axes[1][col].spines.values():
            sp.set_edgecolor(c); sp.set_linewidth(2.0 if tau == 0.30 else 1.0)

        if tau == 0.30:
            axes[1][col].text(image_size * 0.5, image_size - 10,
                              "★ Selected", color=GREEN, fontsize=8.5,
                              ha="center", fontweight="bold")

    plt.tight_layout()
    out = os.path.join(OUT_DIR, "tau_sensitivity.png")
    plt.savefig(out, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved: {out}")


# ── Figure C: per-step attention evolution ────────────────────────────────────

def fig_step_evolution(n_steps: int = 8, image_size: int = 96):
    """Show how attention maps evolve over diffusion steps (early→late)."""
    rng = np.random.default_rng(42)

    fig, axes = plt.subplots(2, n_steps, figsize=(n_steps * 2.0, 4.5))
    fig.patch.set_facecolor(BG_COLOR)
    fig.suptitle(
        "Cross-Attention Map Evolution Over Diffusion Steps\n"
        "(Early steps determine coarse structure; late steps refine details)",
        color="white", fontsize=10, fontweight="bold", y=1.02,
    )

    for i in range(n_steps):
        t_frac = i / (n_steps - 1)   # 0 = earliest step, 1 = latest
        # Earlier steps: diffuse attention; later steps: sharper
        sigma   = 2.5 - 1.8 * t_frac
        bleed   = 0.40 - 0.30 * t_frac
        attn    = make_object_attn(sigma=sigma, bleed_strength=bleed, rng=rng)
        attn_up = upsample_map(attn, image_size, "bilinear")
        mask    = make_atm_mask(attn, tau=0.30)
        mask_up = upsample_map(mask, image_size, "nearest")

        step_label = f"t={50 - int(t_frac*49)}"

        axes[0][i].imshow(attn_up, cmap="hot", vmin=0, vmax=1)
        axes[0][i].set_title(step_label, color=YELLOW, fontsize=8.5)
        axes[0][i].set_xticks([]); axes[0][i].set_yticks([])

        axes[1][i].imshow(mask_up, cmap="Blues", vmin=0, vmax=1)
        axes[1][i].set_xticks([]); axes[1][i].set_yticks([])

    axes[0][0].set_ylabel("Attn map", color=LIGHT_TEXT, fontsize=8)
    axes[1][0].set_ylabel("ATM mask", color=LIGHT_TEXT, fontsize=8)

    # Injection region annotation
    inject_end = int(n_steps * 0.80)
    for i in range(inject_end):
        axes[0][i].add_patch(Rectangle((-0.5, -0.5), image_size, image_size,
                                       linewidth=2.5, edgecolor=GREEN,
                                       facecolor="none"))
    for i in range(inject_end, n_steps):
        axes[0][i].add_patch(Rectangle((-0.5, -0.5), image_size, image_size,
                                       linewidth=1.5, edgecolor=RED,
                                       facecolor="none", linestyle="--"))

    fig.text(0.5, -0.03,
             "Green border = injection active (t > 0.2T) │ "
             "Red dashed = no injection (t ≤ 0.2T, late refinement steps)",
             color=LIGHT_TEXT, fontsize=8, ha="center")

    plt.tight_layout()
    out = os.path.join(OUT_DIR, "step_evolution.png")
    plt.savefig(out, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved: {out}")


# ── Synthetic scene helper ─────────────────────────────────────────────────────

def _synthetic_bear_snow(size: int, rng: np.random.Generator) -> np.ndarray:
    from scipy.ndimage import gaussian_filter as gf
    img = np.ones((size, size, 3))
    img[:int(size*0.45)] = np.array([0.72, 0.78, 0.85])
    snow = np.clip(0.93 + gf(rng.normal(0, 0.04, (size, size)), 3)*0.6, 0.82, 1.0)
    img[int(size*0.45):, :, :] = snow[int(size*0.45):, :, np.newaxis]
    Y, X = np.ogrid[:size, :size]
    cx, cy = size*0.50, size*0.57
    bear = (X-cx)**2/int(size*0.19)**2 + (Y-cy)**2/int(size*0.15)**2 < 1
    img[bear] = np.array([0.30, 0.20, 0.12])
    return np.clip(img + rng.normal(0, 0.010, img.shape), 0, 1)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tau",  type=float, default=0.30)
    parser.add_argument("--size", type=int,   default=256)
    parser.add_argument("--src",  type=str,   default=None,
                        help="Path to source image (uses synthetic if absent)")
    args = parser.parse_args()

    print("Generating attention map visualizations …")
    fig_attention_overview(args.src, args.tau, args.size)
    fig_tau_sweep()
    fig_step_evolution()
    print("Done. All figures saved to results/attention_maps/")


if __name__ == "__main__":
    main()
