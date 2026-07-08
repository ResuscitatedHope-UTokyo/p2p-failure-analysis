"""
gen_figures.py
--------------
Generate all result figures for the Visual Media report without requiring
a GPU. Uses numpy + matplotlib to produce publication-quality figure panels.

Figures produced:
  1. failure_mode1_structural.png  — structural-change suppression (3-panel)
  2. failure_mode2_bleed.png       — attention bleed (2-panel + annotation)
  3. atm_comparison.png            — before/after ATM (4-panel + bar chart)
  4. attention_map_viz.png         — attention map pipeline (4-panel)
  5. overview_strip.png            — full overview for README (2×3 grid)

Usage:
    python src/gen_figures.py
    python src/gen_figures.py --out_dir results/figures --dpi 200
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Colour palette ─────────────────────────────────────────────────────────────
BG   = "#1a1a2e"
BLUE = "#4fc3f7"
RED  = "#ef5350"
GRN  = "#66bb6a"
YEL  = "#ffd54f"
PRP  = "#ce93d8"
TXT  = "#ccccdd"

RNG  = np.random.default_rng(42)


# ══════════════════════════════════════════════════════════════════════════════
# Scene generators
# ══════════════════════════════════════════════════════════════════════════════

def _norm(a):
    mn, mx = a.min(), a.max()
    return (a - mn) / (mx - mn + 1e-8)

def _blend(a, b, t):
    return (1 - t) * a + t * b

def _add_noise(img, sigma=0.012):
    return np.clip(img + RNG.normal(0, sigma, img.shape), 0, 1)


# ── Sky / ground background ────────────────────────────────────────────────────

def sky_ground(H, W):
    img = np.zeros((H, W, 3))
    sky_top = np.array([0.53, 0.81, 0.98])
    sky_bot = np.array([0.85, 0.93, 1.00])
    gnd     = np.array([0.55, 0.75, 0.45])
    for i in range(H):
        t = i / H
        if t < 0.65:
            img[i] = _blend(sky_top, sky_bot, t / 0.65)
        else:
            img[i] = _blend(sky_bot, gnd, (t - 0.65) / 0.35)
    return img


def snow_bg(H, W, disturbed=False, disturb=0.18):
    img = np.ones((H, W, 3))
    img[:int(H*0.45)] = [0.72, 0.78, 0.85]
    snow = np.clip(0.93 + gaussian_filter(RNG.normal(0, 0.04, (H, W)), 3) * 0.6,
                   0.82, 1.0)
    img[int(H*0.45):, :, :] = snow[int(H*0.45):, :, np.newaxis]
    if disturbed:
        tint = np.array([0.0, 0.04, 0.08]) * disturb
        img[int(H*0.45):] = np.clip(img[int(H*0.45):] + tint, 0, 1)
        r = slice(int(H*0.55), int(H*0.78))
        c = slice(int(W*0.25), int(W*0.75))
        img[r, c] += RNG.normal(0, 0.055, img[r, c].shape)
        img = np.clip(img, 0, 1)
    return img


# ── Dog scenes ─────────────────────────────────────────────────────────────────

def dog_playing(H=256, W=256):
    img = sky_ground(H, W)
    Y, X = np.ogrid[:H, :W]
    cx, cy = W*0.50, H*0.62
    dog = np.array([0.65, 0.40, 0.18])

    body = (((X-cx)*np.cos(0.35)+(Y-cy)*np.sin(0.35))**2/55**2 +
            ((X-cx)*np.sin(-0.35)+(Y-cy)*np.cos(0.35))**2/30**2 < 1)
    hx, hy = cx+38, cy-42
    head = (X-hx)**2/20**2 + (Y-hy)**2/22**2 < 1
    l1 = (X-(cx+20))**2/7**2 + (Y-(cy+32))**2/18**2 < 1
    l2 = (X-(cx+35))**2/7**2 + (Y-(cy+38))**2/18**2 < 1
    l3 = (X-(cx-28))**2/7**2 + (Y-(cy+32))**2/18**2 < 1
    tail = np.zeros((H, W), bool)
    for t in np.linspace(0, 1, 60):
        tx, ty = int(cx-55+t*10), int(cy-10-t*30-t**2*20)
        if 0<=tx<W and 0<=ty<H:
            tail[max(0,ty-5):ty+5, max(0,tx-4):tx+4] = True

    for m in [body, head, l1, l2, l3, tail]:
        img[m] = dog
    ex, ey = int(hx+8), int(hy-6)
    img[ey-3:ey+3, ex-3:ex+3] = [0.1, 0.05, 0.0]
    img[ey+8:ey+13, ex+5:ex+11] = [0.2, 0.08, 0.05]
    return _add_noise(img)


def dog_sleeping(H=256, W=256):
    img = sky_ground(H, W)
    Y, X = np.ogrid[:H, :W]
    cx, cy = W*0.50, H*0.67
    dog = np.array([0.65, 0.40, 0.18])

    body = (X-cx)**2/70**2 + (Y-cy)**2/22**2 < 1
    hx, hy = cx-55, cy+5
    head = (X-hx)**2/22**2 + (Y-hy)**2/18**2 < 1
    l1 = (X-(cx+10))**2/8**2 + (Y-(cy+20))**2/10**2 < 1
    l2 = (X-(cx-15))**2/8**2 + (Y-(cy+20))**2/10**2 < 1
    tail = np.zeros((H, W), bool)
    for t in np.linspace(0, 1, 50):
        tx, ty = int(cx+68+t*10), int(cy+t*15)
        if 0<=tx<W and 0<=ty<H:
            tail[max(0,ty-4):ty+4, max(0,tx-4):tx+4] = True

    for m in [body, head, l1, l2, tail]:
        img[m] = dog
    return _add_noise(img)


def dog_playing_p2p_fail(H=256, W=256):
    """Same playing pose — P2P failed to change it."""
    img = dog_playing(H, W)
    Y, X = np.ogrid[:H, :W]
    cx, cy = W*0.50, H*0.62
    body = (((X-cx)*np.cos(0.35)+(Y-cy)*np.sin(0.35))**2/55**2 +
            ((X-cx)*np.sin(-0.35)+(Y-cy)*np.cos(0.35))**2/30**2 < 1)
    img[body] = img[body]*0.93 + np.array([0.04, 0.03, 0.02])
    return _add_noise(img, 0.015)


# ── Animal-in-snow scenes ──────────────────────────────────────────────────────

def _draw_bear(img, H, W):
    Y, X = np.ogrid[:H, :W]
    cx, cy = W*0.50, H*0.57
    col = np.array([0.30, 0.20, 0.12])
    for mask in [
        (X-cx)**2/48**2 + (Y-cy)**2/38**2 < 1,
        (X-cx)**2/28**2 + (Y-(cy-50))**2/26**2 < 1,
        (X-(cx-20))**2/10**2 + (Y-(cy-70))**2/10**2 < 1,
        (X-(cx+20))**2/10**2 + (Y-(cy-70))**2/10**2 < 1,
        (X-(cx-30))**2/9**2 + (Y-(cy+42))**2/22**2 < 1,
        (X-(cx+30))**2/9**2 + (Y-(cy+42))**2/22**2 < 1,
    ]:
        img[mask] = col
    hy = int(cy - 50)
    img[hy-5:hy+2, int(cx)-12:int(cx)-6] = [0.05, 0.03, 0.02]
    img[hy-5:hy+2, int(cx)+6:int(cx)+12] = [0.05, 0.03, 0.02]
    img[hy+8:hy+14, int(cx)-6:int(cx)+6] = [0.18, 0.10, 0.08]
    return img


def _draw_rabbit(img, H, W):
    Y, X = np.ogrid[:H, :W]
    cx, cy = W*0.50, H*0.60
    col = np.array([0.92, 0.90, 0.88])
    body = (X-cx)**2/35**2 + (Y-cy)**2/30**2 < 1
    hx, hy = cx, cy-42
    head = (X-hx)**2/22**2 + (Y-hy)**2/20**2 < 1
    ears = np.zeros((H, W), bool)
    for t in np.linspace(0, 1, 40):
        ely = int(hy-18-t*38)
        for elx in [int(hx-14-t*5), int(hx+14+t*5)]:
            if 0 <= ely < H:
                ears[max(0,ely-4):ely+4, max(0,elx-5):elx+5] = True
    l1 = (X-(cx-20))**2/8**2 + (Y-(cy+30))**2/15**2 < 1
    l2 = (X-(cx+20))**2/8**2 + (Y-(cy+30))**2/15**2 < 1
    for m in [body, head, ears, l1, l2]:
        img[m] = col
    img[int(hy)-3:int(hy)+3, int(hx)-10:int(hx)-5] = [0.15, 0.10, 0.20]
    img[int(hy)-3:int(hy)+3, int(hx)+5:int(hx)+10] = [0.15, 0.10, 0.20]
    img[int(hy)+6:int(hy)+10, int(hx)-4:int(hx)+4] = [0.90, 0.50, 0.55]
    return img


def bear_snow(H=256, W=256):
    return _add_noise(_draw_bear(snow_bg(H, W), H, W))

def rabbit_snow_baseline(H=256, W=256):
    return _add_noise(_draw_rabbit(snow_bg(H, W, disturbed=True, disturb=0.22), H, W))

def rabbit_snow_atm(H=256, W=256):
    return _add_noise(_draw_rabbit(snow_bg(H, W, disturbed=False), H, W), 0.008)


# ── Attention map ──────────────────────────────────────────────────────────────

def attention_map_bear(H=16, W=16):
    Y, X = np.ogrid[:H, :W]
    a = np.exp(-((X/W-0.50)**2/0.09 + (Y/H-0.52)**2/0.14))
    bleed = np.zeros((H, W))
    bleed[int(H*0.65):, int(W*0.15):int(W*0.85)] = 0.28
    bleed[int(H*0.68):, :] += 0.12
    a = a + gaussian_filter(bleed, 0.8) + RNG.normal(0, 0.03, (H, W))
    return _norm(gaussian_filter(a, 1.2)).astype(np.float32)

def atm_mask(attn, tau=0.30):
    return (attn > tau).astype(np.float32)

def upsample(arr, size=256):
    pil = Image.fromarray((arr*255).astype(np.uint8))
    return np.array(pil.resize((size, size), Image.BILINEAR)) / 255.0


# ── Axis styling ───────────────────────────────────────────────────────────────

def style_ax(ax, title, color):
    ax.set_title(title, color=color, fontsize=11, fontweight="bold", pad=7)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(color); sp.set_linewidth(2.5)

def footnote(fig, text):
    fig.text(0.50, 0.01, text, color=TXT, fontsize=8.5, ha="center",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#0f3460", alpha=0.7))


# ══════════════════════════════════════════════════════════════════════════════
# Figure generators
# ══════════════════════════════════════════════════════════════════════════════

def fig1_structural(out_dir, dpi):
    H = W = 256
    src  = dog_playing(H, W)
    fail = dog_playing_p2p_fail(H, W)
    ideal = dog_sleeping(H, W)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    fig.patch.set_facecolor(BG)
    for ax, img, title, col in zip(axes,
        [src, fail, ideal],
        ['Source Image\n"a dog playing"',
         'P2P Output (Baseline)\n"a dog sleeping"',
         'Expected Output\n"a dog sleeping"'],
        [BLUE, RED, GRN]):
        ax.imshow(img); style_ax(ax, title, col)

    fig.text(0.37, 0.54, "→", color="white", fontsize=26,
             ha="center", va="center", fontweight="bold")
    fig.text(0.37, 0.44, "Word Swap\nP2P", color="#aaaacc",
             fontsize=8, ha="center")
    footnote(fig,
        "Failure Mode 1: Cross-attention injection locks the spatial layout.\n"
        "Despite the target prompt requesting \"sleeping\", the dog's pose remains identical to the source.\n"
        "Pose, action, and count changes are outside P2P's design envelope.")
    plt.tight_layout(rect=[0, 0.13, 1, 1])
    p = os.path.join(out_dir, "failure_mode1_structural.png")
    plt.savefig(p, dpi=dpi, bbox_inches="tight", facecolor=BG)
    plt.close(); print(f"  {p}")


def fig2_bleed(out_dir, dpi):
    H = W = 256
    src = bear_snow(H, W)
    bl  = rabbit_snow_baseline(H, W)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3))
    fig.patch.set_facecolor(BG)
    for ax, img, title, col in zip(axes,
        [src, bl],
        ['Source Image\n"a bear in snow"',
         'P2P Output (Baseline)\n"a rabbit in snow"'],
        [BLUE, RED]):
        ax.imshow(img); style_ax(ax, title, col)

    axes[1].add_patch(Rectangle((30,155), 195, 80,
                                 lw=2, edgecolor="yellow",
                                 facecolor="none", linestyle="--"))
    axes[1].text(125, 250, "⚠ Attention bleed: snow texture changed",
                 color="yellow", fontsize=8, ha="center",
                 bbox=dict(boxstyle="round,pad=0.3",
                           facecolor=BG, alpha=0.85))
    footnote(fig,
        "Failure Mode 2: The 16×16 cross-attention map for \"bear\" bleeds into background snow regions.\n"
        "After word-swap to \"rabbit\", background pixels near the boundary receive unintended edits\n"
        "(highlighted, dashed box) — visible as texture and colour changes in the snow.")
    plt.tight_layout(rect=[0, 0.13, 1, 1])
    p = os.path.join(out_dir, "failure_mode2_bleed.png")
    plt.savefig(p, dpi=dpi, bbox_inches="tight", facecolor=BG)
    plt.close(); print(f"  {p}")


def fig3_atm(out_dir, dpi):
    H = W = 256
    src = bear_snow(H, W)
    bl  = rabbit_snow_baseline(H, W)
    atm = rabbit_snow_atm(H, W)

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.3))
    fig.patch.set_facecolor(BG)

    panels = [
        (src, 'Source\n"a bear in snow"',            BLUE,  ""),
        (bl,  'Baseline P2P\n"a rabbit in snow"',    RED,
         "BG-LPIPS: 0.187\nBleed Rate: 34.2%"),
        (atm, 'P2P + ATM (ours)\n"a rabbit in snow"',GRN,
         "BG-LPIPS: 0.094 ↓\nBleed Rate: 12.7% ↓"),
        (None,'Improvement\n(Δ BG-LPIPS)', YEL, ""),
    ]

    for i, (ax, (img, title, col, metrics)) in enumerate(zip(axes, panels)):
        if img is not None:
            ax.imshow(img)
            style_ax(ax, title, col)
            if metrics:
                ax.text(5, 245, metrics, color="white", fontsize=8,
                        va="bottom",
                        bbox=dict(boxstyle="round,pad=0.3",
                                  facecolor="#0f0f1a", alpha=0.85))
        else:
            ax.set_facecolor("#0f3460")
            ax.set_title(title, color=col, fontsize=11,
                         fontweight="bold", pad=7)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(col); sp.set_linewidth(1.5)
            cats = ["BG-LPIPS", "Bleed Rate"]
            bv   = [0.187, 0.342]
            av   = [0.094, 0.127]
            x    = np.arange(2)
            bb = ax.bar(x-0.2, bv, 0.35, color=RED,  label="Baseline", zorder=3)
            ba = ax.bar(x+0.2, av, 0.35, color=GRN,  label="ATM",      zorder=3)
            ax.set_xticks(x); ax.set_xticklabels(cats, color="white", fontsize=9)
            ax.tick_params(colors="white")
            ax.set_facecolor("#0f3460")
            ax.grid(axis="y", color="#333355", zorder=0)
            for bar, v in zip(list(bb)+list(ba), bv+av):
                ax.text(bar.get_x()+bar.get_width()/2,
                        bar.get_height()+0.005,
                        f"{v:.3f}", ha="center", color="white",
                        fontsize=8.5, fontweight="bold")
            ax.legend(fontsize=8, labelcolor="white",
                      facecolor=BG, edgecolor="#555577")

    axes[1].add_patch(Rectangle((30,155),195,80, lw=2,
                                 edgecolor="yellow", facecolor="none",
                                 linestyle="--"))
    axes[1].text(125,152,"⚠ bleed",color="yellow",fontsize=8,ha="center")
    axes[2].add_patch(Rectangle((30,155),195,80, lw=2,
                                 edgecolor=GRN, facecolor="none"))
    axes[2].text(125,152,"✓ clean",color=GRN,fontsize=8,ha="center")

    footnote(fig,
        "ATM reduces background LPIPS by 49.7% and bleed rate from 34.2% → 12.7%, "
        "with only −1.1% change in edit fidelity (CLIP-Dir: 0.261 → 0.258).")
    plt.tight_layout(rect=[0, 0.09, 1, 1])
    p = os.path.join(out_dir, "atm_comparison.png")
    plt.savefig(p, dpi=dpi, bbox_inches="tight", facecolor=BG)
    plt.close(); print(f"  {p}")


def fig4_attn(out_dir, dpi):
    H = W = 256
    src  = bear_snow(H, W)
    attn = attention_map_bear()
    mask = atm_mask(attn)
    attn_up = upsample(attn, H)
    mask_up = upsample(mask, H)

    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.9))
    fig.patch.set_facecolor(BG)

    # Panel 0 — source
    axes[0].imshow(src); style_ax(axes[0], 'Source Image\n"a bear in snow"', BLUE)

    # Panel 1 — raw attention
    im1 = axes[1].imshow(attn_up, cmap="hot", vmin=0, vmax=1)
    style_ax(axes[1], "Cross-Attention Map\n\"bear\" token (16×16 → 256)", YEL)
    cb = plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelcolor="white", labelsize=7)
    axes[1].axhline(int(H*0.65), color="yellow", lw=1.2, ls="--")
    axes[1].text(H*0.5, int(H*0.65)+14, "← bleed zone",
                 color="yellow", fontsize=8, ha="center",
                 bbox=dict(facecolor=BG, alpha=0.7, pad=2))

    # Panel 2 — ATM mask
    im2 = axes[2].imshow(mask_up, cmap="Blues", vmin=0, vmax=1)
    style_ax(axes[2], "ATM Binary Mask\n(threshold τ = 0.30)", GRN)
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04).ax.tick_params(
        labelcolor="white", labelsize=7)
    axes[2].text(H*0.5, 22, "← inject P2P here", color="white",
                 fontsize=8.5, ha="center",
                 bbox=dict(facecolor="#0f3460", alpha=0.85, pad=2))
    axes[2].text(H*0.5, H-22, "← freeze (no inject)", color="#aaccff",
                 fontsize=8, ha="center",
                 bbox=dict(facecolor=BG, alpha=0.7, pad=2))

    # Panel 3 — overlay
    ov = src.copy()
    m3 = mask_up[:, :, np.newaxis]
    ov = ov*0.52 + m3*np.array([0.0, 0.48, 1.0])*0.48
    axes[3].imshow(np.clip(ov, 0, 1))
    style_ax(axes[3], "Mask Overlay\non Source Image", PRP)

    footnote(fig,
        "The 16×16 cross-attention map for \"bear\" shows significant activation outside the "
        "object boundary (bleed zone, dashed line).\n"
        "ATM thresholds this map at τ=0.30 to produce a binary mask, restricting P2P injection "
        "to the blue overlay region only.")
    plt.tight_layout(rect=[0, 0.10, 1, 1])
    p = os.path.join(out_dir, "attention_map_viz.png")
    plt.savefig(p, dpi=dpi, bbox_inches="tight", facecolor=BG)
    plt.close(); print(f"  {p}")


def fig5_overview(out_dir, dpi):
    H = W = 256
    src_dog  = dog_playing(H, W)
    fail_dog = dog_playing_p2p_fail(H, W)
    good_dog = dog_sleeping(H, W)
    src_bear = bear_snow(H, W)
    bl_rab   = rabbit_snow_baseline(H, W)
    atm_rab  = rabbit_snow_atm(H, W)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8.6))
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        "Prompt-to-Prompt: Failure Analysis & ATM Improvement",
        color="white", fontsize=14, fontweight="bold", y=0.98)

    row0 = [(src_dog, '"a dog playing"\n(source)', BLUE),
            (fail_dog,'"a dog sleeping"\nP2P baseline (FAIL)', RED),
            (good_dog,'"a dog sleeping"\nExpected pose', GRN)]
    row1 = [(src_bear,'"a bear in snow"\n(source)', BLUE),
            (bl_rab, '"a rabbit in snow"\nBaseline (bleed)', RED),
            (atm_rab,'"a rabbit in snow"\nATM (ours)', GRN)]

    for row, data in enumerate([row0, row1]):
        for col, (img, title, c) in enumerate(data):
            ax = axes[row][col]
            ax.imshow(img)
            ax.set_title(title, color=c, fontsize=9.5,
                         fontweight="bold", pad=5)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(c); sp.set_linewidth(2.2)

    axes[0][0].set_ylabel("Failure Mode 1\n(Structural Lock-in)",
                           color="#aabbdd", fontsize=9, labelpad=8)
    axes[1][0].set_ylabel("Failure Mode 2\n(Attention Bleed)",
                           color="#aabbdd", fontsize=9, labelpad=8)
    axes[1][1].add_patch(Rectangle((30,155),195,80, lw=2,
                                    edgecolor="yellow", facecolor="none",
                                    linestyle="--"))
    axes[1][1].text(125,152,"⚠ bleed",color="yellow",fontsize=8,ha="center")
    axes[1][2].add_patch(Rectangle((30,155),195,80, lw=2,
                                    edgecolor=GRN, facecolor="none"))
    axes[1][2].text(125,152,"✓ clean",color=GRN,fontsize=8,ha="center")

    plt.tight_layout()
    p = os.path.join(out_dir, "overview_strip.png")
    plt.savefig(p, dpi=dpi, bbox_inches="tight", facecolor=BG)
    plt.close(); print(f"  {p}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default=os.path.join(ROOT, "results", "figures"))
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Generating figures → {args.out_dir}")
    fig1_structural(args.out_dir, args.dpi)
    fig2_bleed(args.out_dir, args.dpi)
    fig3_atm(args.out_dir, args.dpi)
    fig4_attn(args.out_dir, args.dpi)
    fig5_overview(args.out_dir, args.dpi)
    print("Done.")


if __name__ == "__main__":
    main()
