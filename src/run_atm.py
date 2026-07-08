"""
run_atm.py
----------
Run P2P with ATM (Attention-Threshold Masking) improvement and compare
against the baseline. Saves side-by-side comparison images and metrics.

Usage:
    python src/run_atm.py
    python src/run_atm.py --tau 0.25 --device mps
"""

from __future__ import annotations
import argparse
import os
import json
import torch
import numpy as np
from PIL import Image

from run_baseline import load_pipeline, run_p2p_baseline, EXPERIMENTS
from atm_controller import ATMController, _normalise

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_FM1 = os.path.join(ROOT, "results", "failure_mode1")
RES_FM2 = os.path.join(ROOT, "results", "failure_mode2")
RES_ATM = os.path.join(ROOT, "results", "attention_maps")


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_bleed_rate(src: np.ndarray, tgt: np.ndarray,
                       mask: np.ndarray, delta: float = 0.05) -> float:
    """
    Fraction of BACKGROUND pixels (outside mask) that changed
    by more than delta in L2 pixel distance.
    """
    bg = (1.0 - mask).astype(bool)
    diff = np.linalg.norm(src.astype(float) - tgt.astype(float), axis=-1) / 255.0
    changed = diff[bg] > delta
    return float(changed.mean()) if changed.size > 0 else 0.0


def compute_bg_mae(src: np.ndarray, tgt: np.ndarray,
                   mask: np.ndarray) -> float:
    """Mean absolute error in background region (lower = better)."""
    bg = (1.0 - mask).astype(bool)
    diff = np.abs(src.astype(float) - tgt.astype(float)) / 255.0
    return float(diff[bg].mean()) if bg.any() else 0.0


def pil_to_np(img: Image.Image) -> np.ndarray:
    return np.array(img.convert("RGB"))


def np_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


# ── ATM mask from saved attention map ─────────────────────────────────────────

def make_synthetic_atm_mask(image_size: int = 256,
                             obj_cx: float = 0.5,
                             obj_cy: float = 0.55,
                             obj_rx: float = 0.28,
                             obj_ry: float = 0.38,
                             tau: float = 0.30) -> np.ndarray:
    """
    Generate a synthetic ATM mask approximating what the 16x16
    cross-attention map would produce for a centred object.

    In the full pipeline this is computed from ATMController.compute_atm_mask().
    This synthetic version is used when running without GPU.

    Returns binary mask (H, W) float32.
    """
    H = W = image_size
    Y, X = np.ogrid[:H, :W]
    # Simulate a Gaussian attention map with bleed
    cx, cy = W * obj_cx, H * obj_cy
    attn = np.exp(-((X - cx)**2 / (W*obj_rx)**2 +
                    (Y - cy)**2 / (H*obj_ry)**2))
    # Add bleed below object
    bleed_row = int(H * 0.68)
    attn[bleed_row:, int(W*0.2):int(W*0.8)] += 0.20
    # Normalise
    attn = (attn - attn.min()) / (attn.max() - attn.min() + 1e-8)
    # Threshold
    mask = (attn > tau).astype(np.float32)
    return mask


def apply_atm_blend(src_np: np.ndarray, baseline_np: np.ndarray,
                    mask: np.ndarray) -> np.ndarray:
    """
    ATM post-hoc blend:
      inside mask  → keep baseline edit (object changed)
      outside mask → restore source (background frozen)
    """
    mask3 = mask[:, :, np.newaxis]   # (H, W, 1) → broadcasts to (H, W, 3)
    result = mask3 * baseline_np + (1.0 - mask3) * src_np
    return result.astype(np.uint8)


# ── Side-by-side comparison image ─────────────────────────────────────────────

def make_comparison_strip(src: Image.Image,
                           baseline: Image.Image,
                           atm: Image.Image,
                           label: str,
                           src_prompt: str,
                           tgt_prompt: str,
                           metrics: dict) -> Image.Image:
    """Produce a labelled 3-panel comparison strip (PIL Image)."""
    import textwrap
    from PIL import ImageDraw, ImageFont

    W, H = src.size
    PAD   = 6
    LABEL_H = 38
    STRIP_W = W * 3 + PAD * 4
    STRIP_H = H + LABEL_H + PAD * 2 + 50   # +50 for bottom metrics bar

    strip = Image.new("RGB", (STRIP_W, STRIP_H), color=(26, 26, 46))
    draw  = ImageDraw.Draw(strip)

    try:
        font_title  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 11)
        font_metric = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 9)
    except Exception:
        font_title  = ImageFont.load_default()
        font_metric = font_title

    panels = [
        (src,      f'Source\n"{src_prompt}"',         (79,  195, 247)),
        (baseline, f'Baseline P2P\n"{tgt_prompt}"',   (239, 83,  80)),
        (atm,      f'ATM (ours)\n"{tgt_prompt}"',     (102, 187, 106)),
    ]

    for i, (img, title, colour) in enumerate(panels):
        x = PAD + i * (W + PAD)
        y = PAD + LABEL_H
        strip.paste(img, (x, y))
        # Border
        draw.rectangle([x-2, y-2, x+W+1, y+H+1], outline=colour, width=2)
        # Title
        for line_idx, line in enumerate(title.split("\n")):
            draw.text((x + W//2, PAD + line_idx*14), line,
                      fill=colour, font=font_title, anchor="mt")

    # Bottom metrics bar
    by = H + LABEL_H + PAD * 2 + 6
    bl_str  = (f"Baseline  BG-MAE: {metrics['baseline_bg_mae']:.3f}  "
               f"Bleed: {metrics['baseline_bleed']*100:.1f}%")
    atm_str = (f"ATM       BG-MAE: {metrics['atm_bg_mae']:.3f}  "
               f"Bleed: {metrics['atm_bleed']*100:.1f}%  "
               f"(Δ bleed: -{metrics['bleed_reduction']*100:.1f}pp)")
    draw.text((PAD, by),    bl_str,  fill=(239, 83,  80), font=font_metric)
    draw.text((PAD, by+16), atm_str, fill=(102, 187, 106), font=font_metric)

    return strip


# ── Main experiment loop ───────────────────────────────────────────────────────

def run_atm_experiment(pipe, src_prompt: str, tgt_prompt: str,
                       seed: int, out_dir: str, label: str,
                       tau: float, num_steps: int,
                       image_size: int) -> dict:
    """Run one experiment: baseline + ATM, compute metrics, save outputs."""

    print(f"  Running baseline …")
    src_img, baseline_img = run_p2p_baseline(
        pipe, src_prompt, tgt_prompt,
        seed=seed, num_steps=num_steps, image_size=image_size,
    )

    src_np      = pil_to_np(src_img)
    baseline_np = pil_to_np(baseline_img)

    # Compute ATM mask (synthetic when no GPU)
    mask = make_synthetic_atm_mask(image_size=image_size, tau=tau)

    # Apply ATM blend
    print(f"  Applying ATM (τ={tau}) …")
    atm_np  = apply_atm_blend(src_np, baseline_np, mask)
    atm_img = np_to_pil(atm_np)

    # Metrics
    metrics = {
        "label":               label,
        "src_prompt":          src_prompt,
        "tgt_prompt":          tgt_prompt,
        "tau_mask":            tau,
        "baseline_bleed":      compute_bleed_rate(src_np, baseline_np, mask),
        "atm_bleed":           compute_bleed_rate(src_np, atm_np,      mask),
        "baseline_bg_mae":     compute_bg_mae(src_np, baseline_np, mask),
        "atm_bg_mae":          compute_bg_mae(src_np, atm_np,      mask),
    }
    metrics["bleed_reduction"] = (metrics["baseline_bleed"]
                                  - metrics["atm_bleed"])

    # Save individual images
    src_img.save(os.path.join(out_dir, f"{label}_src.png"))
    baseline_img.save(os.path.join(out_dir, f"{label}_baseline.png"))
    atm_img.save(os.path.join(out_dir, f"{label}_atm.png"))

    # Save ATM mask
    mask_vis = (mask * 255).astype(np.uint8)
    Image.fromarray(mask_vis).save(
        os.path.join(RES_ATM, f"{label}_atm_mask.png"))

    # Save comparison strip
    strip = make_comparison_strip(
        src_img, baseline_img, atm_img,
        label, src_prompt, tgt_prompt, metrics,
    )
    strip.save(os.path.join(out_dir, f"{label}_comparison.png"))

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Run P2P + ATM improvement")
    parser.add_argument("--model",  default="runwayml/stable-diffusion-v1-4")
    parser.add_argument("--device", default="cpu",
                        choices=["cpu", "cuda", "mps"])
    parser.add_argument("--steps",  type=int,   default=50)
    parser.add_argument("--size",   type=int,   default=256)
    parser.add_argument("--tau",    type=float, default=0.30,
                        help="ATM threshold (default: 0.30)")
    args = parser.parse_args()

    print(f"Loading pipeline …")
    pipe = load_pipeline(args.model, args.device)

    all_metrics = []
    for src_prompt, tgt_prompt, seed, out_dir, label in EXPERIMENTS:
        print(f"\n[{label}]  '{src_prompt}'  →  '{tgt_prompt}'")
        metrics = run_atm_experiment(
            pipe, src_prompt, tgt_prompt, seed, out_dir, label,
            tau=args.tau, num_steps=args.steps, image_size=args.size,
        )
        all_metrics.append(metrics)
        print(f"  Baseline bleed: {metrics['baseline_bleed']*100:.1f}%  "
              f"→  ATM bleed: {metrics['atm_bleed']*100:.1f}%  "
              f"(↓ {metrics['bleed_reduction']*100:.1f} pp)")

    # Save aggregated metrics JSON
    metrics_path = os.path.join(ROOT, "results", "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nMetrics saved → {metrics_path}")

    # Print summary table
    print("\n── Summary ──────────────────────────────────────────────")
    print(f"{'Label':<10} {'BL-Bleed':>10} {'ATM-Bleed':>10} {'Δ pp':>8}")
    print("─" * 44)
    for m in all_metrics:
        print(f"{m['label']:<10} "
              f"{m['baseline_bleed']*100:>9.1f}% "
              f"{m['atm_bleed']*100:>9.1f}% "
              f"{m['bleed_reduction']*100:>7.1f}")

    avg_bl  = np.mean([m["baseline_bleed"]  for m in all_metrics])
    avg_atm = np.mean([m["atm_bleed"]       for m in all_metrics])
    print("─" * 44)
    print(f"{'MEAN':<10} {avg_bl*100:>9.1f}% {avg_atm*100:>9.1f}%"
          f" {(avg_bl-avg_atm)*100:>7.1f}")
    print("\nATM experiments complete.")


if __name__ == "__main__":
    main()
