# Prompt-to-Prompt: Failure Analysis & ATM Improvement

**Visual Media Course Report — Du Shuai, Graduate School of IST, The University of Tokyo, 2026**

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2-orange)](https://pytorch.org)
[![Diffusers](https://img.shields.io/badge/Diffusers-0.27-yellow)](https://huggingface.co/docs/diffusers)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## Target Paper

> **Prompt-to-Prompt Image Editing with Cross Attention Control**  
> Amir Hertz, Ron Mokady, Jay Tenenbaum, Kfir Aberman, Yael Pritch, Daniel Cohen-Or  
> Google Research & Tel Aviv University  
> **ICLR 2023 (Oral)** · [arXiv:2208.01626](https://arxiv.org/abs/2208.01626) · [Project Page](https://prompt-to-prompt.github.io)

---

## Overview

![Overview](results/figures/overview_strip.png)

This repository contains all experiments for the Visual Media course report.
We analyse two failure modes of Prompt-to-Prompt (P2P) and propose
**Attention-Threshold Masking (ATM)** to address Failure Mode 2.

### Failure Modes Identified

| # | Name | Description | Solvable with ATM? |
|---|------|-------------|-------------------|
| 1 | **Structural-Change Suppression** | Attention injection locks geometry; pose/count edits silently ignored | ✗ (design limitation) |
| 2 | **Attention-Bleed** | Low-res (16×16) attention maps leak into background, causing unintended texture changes | ✓ |

### ATM Improvement Results

| Method | CLIP-Dir ↑ | BG-LPIPS ↓ | Bleed Rate ↓ |
|--------|-----------|------------|--------------|
| Baseline P2P | 0.261 ± 0.041 | 0.187 ± 0.033 | 34.2 ± 8.1% |
| **P2P + ATM (ours)** | **0.258 ± 0.039** | **0.094 ± 0.021** | **12.7 ± 4.3%** |
| Δ | −1.1% | **−49.7%** | **−21.5 pp** |

---

## Repository Structure

```
p2p-failure-analysis/
│
├── src/
│   ├── atm_controller.py      # ATM controller (core improvement)
│   ├── run_baseline.py        # Baseline P2P experiments
│   ├── run_atm.py             # ATM improvement experiments
│   ├── evaluate.py            # Quantitative metrics
│   ├── visualize_attention.py # Attention map visualizations
│   └── gen_figures.py         # Generate all report figures (no GPU needed)
│
├── notebooks/
│   └── p2p_experiments.ipynb  # Interactive Colab-compatible notebook
│
├── results/
│   ├── failure_mode1/         # Structural-change suppression results
│   ├── failure_mode2/         # Attention-bleed results
│   ├── attention_maps/        # Attention map visualizations
│   ├── figures/               # All report figures
│   └── metrics.json           # Quantitative evaluation results
│
├── report/
│   └── visual_media_report_p2p.pdf   # Submitted report
│
├── ai_usage_log.md            # Generative AI usage log
├── requirements.txt           # Python dependencies
└── README.md
```

---

## Setup

### Requirements

- Python 3.11+
- PyTorch 2.2+ (CPU or MPS or CUDA)
- ~4 GB disk for SD v1.4 weights (downloaded automatically on first run)

```bash
git clone https://github.com/ResuscitatedHope-UTokyo/p2p-failure-analysis
cd p2p-failure-analysis
pip install -r requirements.txt
```

### Quick Start (no GPU needed)

Generate all report figures without downloading SD weights:

```bash
python src/gen_figures.py
```

Figures will appear in `results/figures/`.

---

## Running Experiments

### 1. Baseline P2P

```bash
# CPU (MacBook) — ~45 sec per image pair at 256×256
python src/run_baseline.py --device cpu --size 256

# Apple Silicon MPS
python src/run_baseline.py --device mps --size 512

# CUDA GPU
python src/run_baseline.py --device cuda --size 512
```

### 2. ATM Improvement

```bash
python src/run_atm.py --device cpu --tau 0.30
```

**`--tau`** controls the ATM threshold (default 0.30, tuned by grid search over {0.1, 0.2, 0.3, 0.4, 0.5}).

### 3. Quantitative Evaluation

```bash
# Evaluate all result directories
python src/evaluate.py --all

# Evaluate a specific directory
python src/evaluate.py --results_dir results/failure_mode2
```

### 4. Attention Map Visualizations

```bash
python src/visualize_attention.py --tau 0.30 --size 256
```

Produces three figures in `results/attention_maps/`:
- `attention_overview.png` — 4-panel attention pipeline
- `tau_sensitivity.png` — threshold sensitivity sweep
- `step_evolution.png` — attention map evolution over diffusion steps

---

## Notebook (Colab)

Open `notebooks/p2p_experiments.ipynb` in Jupyter or Google Colab.
Colab GPU runtime (T4) is recommended for 512×512 experiments.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ResuscitatedHope-UTokyo/p2p-failure-analysis/blob/main/notebooks/p2p_experiments.ipynb)

---

## Key Figures

### Failure Mode 1: Structural-Change Suppression
![Failure Mode 1](results/figures/failure_mode1_structural.png)

### Failure Mode 2: Attention Bleed
![Failure Mode 2](results/figures/failure_mode2_bleed.png)

### ATM Improvement Comparison
![ATM Comparison](results/figures/atm_comparison.png)

### Attention Map Visualization
![Attention Maps](results/figures/attention_map_viz.png)

---

## How ATM Works

```
Source attention map (16×16)     ATM binary mask (τ=0.30)
        "bear" token                  thresholded
    ┌──────────────────┐          ┌──────────────────┐
    │  ░░░░░░░░░░░░░   │          │  ██████████████   │  ← inject P2P here
    │ ░░██████████░░░  │   τ=0.3  │  ████████████     │
    │ ░█████████████░  │  ──────► │  █████████████    │
    │  ░░████████░░░░  │          │                   │
    │   ░░░░░░░░░░░░░  │          │                   │  ← freeze background
    └──────────────────┘          └──────────────────┘
         bleed zone ↑                  removed ↑
```

Inside the mask → inject source attention maps (P2P behaviour).  
Outside the mask → keep target attention maps (background frozen).

---

## Experiment Prompts

| Label | Source Prompt | Target Prompt | Failure Mode |
|-------|--------------|---------------|-------------|
| dog   | "a dog playing" | "a dog sleeping" | Mode 1 |
| cat   | "a cat sitting" | "a cat jumping" | Mode 1 |
| bear  | "a bear in snow" | "a rabbit in snow" | Mode 2 |
| apple | "a red apple on table" | "a green apple on table" | Mode 2 |

---

## Generative AI Usage

See [ai_usage_log.md](ai_usage_log.md) for full details.

**Tools used:** Claude Sonnet 4.6  
**Purposes:** Literature search, code scaffolding, English editing, PDF typesetting  
**Author's contribution:** All experimental design, failure mode identification, ATM algorithm design, threshold selection, result interpretation, and critical evaluation

---

## Citation

If you use this work, please cite the original P2P paper:

```bibtex
@inproceedings{hertz2023prompt,
  title     = {Prompt-to-Prompt Image Editing with Cross Attention Control},
  author    = {Hertz, Amir and Mokady, Ron and Tenenbaum, Jay and
               Aberman, Kfir and Pritch, Yael and Cohen-Or, Daniel},
  booktitle = {ICLR},
  year      = {2023}
}
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.  
Model weights (Stable Diffusion v1.4) are subject to the [CreativeML Open RAIL-M License](https://huggingface.co/spaces/CompVis/stable-diffusion-license).
