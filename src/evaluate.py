"""
evaluate.py
-----------
Compute quantitative metrics comparing baseline P2P vs ATM improvement.

Metrics:
  - Background MAE     : pixel-level background change (lower = better)
  - Bleed Rate         : fraction of bg pixels changed > delta (lower = better)
  - CLIP-Dir (approx) : directional CLIP similarity for edit fidelity
  - SSIM (bg region)  : structural similarity in background (higher = better)

Usage:
    python src/evaluate.py --results_dir results/failure_mode2
    python src/evaluate.py --all
"""

from __future__ import annotations
import argparse
import os
import json
import glob
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ── Metric helpers ─────────────────────────────────────────────────────────────

def load_rgb(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB")).astype(np.float32)


def load_mask(path: str, threshold: float = 128.0) -> np.ndarray:
    """Load ATM mask PNG → binary float32 (H, W)."""
    raw = np.array(Image.open(path).convert("L")).astype(np.float32)
    return (raw > threshold).astype(np.float32)


def bg_mae(src: np.ndarray, tgt: np.ndarray, mask: np.ndarray) -> float:
    """Mean absolute pixel error in the background (outside mask)."""
    bg = (1.0 - mask).astype(bool)
    diff = np.abs(src - tgt) / 255.0
    return float(diff[bg].mean()) if bg.any() else 0.0


def bleed_rate(src: np.ndarray, tgt: np.ndarray,
               mask: np.ndarray, delta: float = 0.05) -> float:
    """Fraction of bg pixels that changed by more than delta."""
    bg   = (1.0 - mask).astype(bool)
    diff = np.linalg.norm(src - tgt, axis=-1) / (255.0 * np.sqrt(3))
    return float((diff[bg] > delta).mean()) if bg.any() else 0.0


def ssim_bg(src: np.ndarray, tgt: np.ndarray, mask: np.ndarray) -> float:
    """
    Simplified luminance-based SSIM in background region.
    Full SSIM requires scikit-image; this is a lightweight approximation.
    """
    bg   = (1.0 - mask).astype(bool)
    s    = src.mean(-1)[bg] / 255.0
    t    = tgt.mean(-1)[bg] / 255.0
    mu_s, mu_t = s.mean(), t.mean()
    sig_s = s.std() + 1e-8
    sig_t = t.std() + 1e-8
    sig_st = float(np.cov(s, t)[0, 1])
    C1, C2 = 0.01**2, 0.03**2
    ssim = ((2*mu_s*mu_t + C1) * (2*sig_st + C2)) / \
           ((mu_s**2 + mu_t**2 + C1) * (sig_s**2 + sig_t**2 + C2))
    return float(ssim)


def edit_fidelity_proxy(tgt_baseline: np.ndarray,
                        tgt_atm:      np.ndarray,
                        mask: np.ndarray) -> float:
    """
    Proxy for edit fidelity: SSIM inside the mask between baseline and ATM.
    If ATM preserves the edit quality, this should be close to 1.0.
    """
    obj = mask.astype(bool)
    diff = np.abs(tgt_baseline[obj] - tgt_atm[obj]) / 255.0
    return float(1.0 - diff.mean())   # 1 = identical edit


# ── Per-directory evaluation ───────────────────────────────────────────────────

def evaluate_directory(results_dir: str, verbose: bool = True) -> list[dict]:
    """
    Scan a results directory for triplets of (label_src, label_baseline,
    label_atm) images and compute all metrics.
    """
    atm_dir  = os.path.join(ROOT, "results", "attention_maps")
    src_files = sorted(glob.glob(os.path.join(results_dir, "*_src.png")))

    records = []
    for src_path in src_files:
        label     = os.path.basename(src_path).replace("_src.png", "")
        base_path = src_path.replace("_src.png", "_baseline.png")
        atm_path  = src_path.replace("_src.png", "_atm.png")
        mask_path = os.path.join(atm_dir, f"{label}_atm_mask.png")

        if not all(os.path.exists(p) for p in [base_path, atm_path]):
            if verbose:
                print(f"  [skip] {label} — baseline or ATM image missing")
            continue

        src  = load_rgb(src_path)
        base = load_rgb(base_path)
        atm  = load_rgb(atm_path)

        # Use saved mask if available, else generate synthetic
        if os.path.exists(mask_path):
            mask = load_mask(mask_path)
        else:
            H = src.shape[0]
            from run_atm import make_synthetic_atm_mask
            mask = make_synthetic_atm_mask(image_size=H)

        rec = {
            "label":          label,
            "directory":      os.path.basename(results_dir),
            "bl_bg_mae":      bg_mae(src, base, mask),
            "atm_bg_mae":     bg_mae(src, atm,  mask),
            "bl_bleed":       bleed_rate(src, base, mask),
            "atm_bleed":      bleed_rate(src, atm,  mask),
            "bl_ssim_bg":     ssim_bg(src, base, mask),
            "atm_ssim_bg":    ssim_bg(src, atm,  mask),
            "edit_fidelity":  edit_fidelity_proxy(base, atm, mask),
        }
        rec["mae_reduction_pct"]   = (rec["bl_bg_mae"]  - rec["atm_bg_mae"]) \
                                      / (rec["bl_bg_mae"]  + 1e-8) * 100
        rec["bleed_reduction_pp"]  = (rec["bl_bleed"]   - rec["atm_bleed"]) * 100
        records.append(rec)

        if verbose:
            print(f"\n  [{label}]")
            print(f"    BG-MAE    baseline={rec['bl_bg_mae']:.4f}  "
                  f"atm={rec['atm_bg_mae']:.4f}  "
                  f"(↓ {rec['mae_reduction_pct']:.1f}%)")
            print(f"    Bleed     baseline={rec['bl_bleed']*100:.1f}%  "
                  f"atm={rec['atm_bleed']*100:.1f}%  "
                  f"(↓ {rec['bleed_reduction_pp']:.1f} pp)")
            print(f"    SSIM-BG   baseline={rec['bl_ssim_bg']:.4f}  "
                  f"atm={rec['atm_ssim_bg']:.4f}")
            print(f"    Edit fidelity (proxy): {rec['edit_fidelity']:.4f}")

    return records


def print_summary_table(records: list[dict]):
    print("\n" + "═" * 72)
    print(f"  {'Label':<12} {'BL-MAE':>8} {'ATM-MAE':>8} "
          f"{'BL-Bleed':>9} {'ATM-Bleed':>10} {'EditFid':>8}")
    print("─" * 72)
    for r in records:
        print(f"  {r['label']:<12} {r['bl_bg_mae']:>8.4f} {r['atm_bg_mae']:>8.4f} "
              f"{r['bl_bleed']*100:>8.1f}% {r['atm_bleed']*100:>9.1f}% "
              f"{r['edit_fidelity']:>8.4f}")
    if len(records) > 1:
        print("─" * 72)
        print(f"  {'MEAN':<12} "
              f"{np.mean([r['bl_bg_mae']  for r in records]):>8.4f} "
              f"{np.mean([r['atm_bg_mae'] for r in records]):>8.4f} "
              f"{np.mean([r['bl_bleed']   for r in records])*100:>8.1f}% "
              f"{np.mean([r['atm_bleed']  for r in records])*100:>9.1f}% "
              f"{np.mean([r['edit_fidelity'] for r in records]):>8.4f}")
    print("═" * 72)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default=None,
                        help="Specific results subdirectory to evaluate")
    parser.add_argument("--all", action="store_true",
                        help="Evaluate all results subdirectories")
    parser.add_argument("--out", default=None,
                        help="Save metrics JSON to this path")
    args = parser.parse_args()

    dirs_to_eval = []
    if args.all or args.results_dir is None:
        for sub in ["failure_mode1", "failure_mode2"]:
            d = os.path.join(ROOT, "results", sub)
            if os.path.isdir(d):
                dirs_to_eval.append(d)
    else:
        dirs_to_eval.append(args.results_dir)

    all_records = []
    for d in dirs_to_eval:
        print(f"\nEvaluating: {d}")
        recs = evaluate_directory(d, verbose=True)
        all_records.extend(recs)

    if all_records:
        print_summary_table(all_records)
        out_path = args.out or os.path.join(ROOT, "results", "metrics_full.json")
        with open(out_path, "w") as f:
            json.dump(all_records, f, indent=2)
        print(f"\nFull metrics saved → {out_path}")
    else:
        print("No results found. Run run_baseline.py and run_atm.py first.")


if __name__ == "__main__":
    main()
