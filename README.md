# Kvasir-MetaHPO

Code for the paper **"Metaheuristic Hyperparameter Optimization for Colorectal Polyp Segmentation: A Comparative Case Study on Kvasir-SEG Dataset."**

We tune a ResNet-34 U-Net on [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) with the Whale Optimization Algorithm (WOA) and Harris Hawks Optimization (HHO), and compare them with grid search, random search and a manual baseline. All methods share one script, one data pipeline and one two-phase evaluation scheme:

1. **Proxy search:** every candidate is trained for 6 epochs and scored by its Dice on a search-validation split.
2. **Final training:** the best candidate is retrained for 40 epochs with three seeds (0, 1, 2) and evaluated once on the held-out test images.

Five hyperparameters are searched: learning rate η, weight decay λ, focal weight w, focal γ and augmentation probability P_A. The loss is `w · Focal(α = 0.25, γ) + (1 − w) · Dice`.

## Files

| File | Purpose |
|---|---|
| `polyp_hpo.py` | training and search script (one method and one encoder per call) |
| `run_all.sh` | runs all methods for both encoders, one queue per GPU, in the background |
| `stop_all.sh` | stops the running queues |
| `summarize.py` | collects all results into `results_summary.csv` and prints LaTeX table rows |
| `make_figures.py` | rebuilds every figure and table from the saved runs |
| `make_log_figs_with_grid.sh` | builds the log-space figures with the (space-independent) grid-search run added |
| `requirements.txt` | Python packages |

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt    # install the PyTorch build that matches your CUDA first, if needed
```

## Data

Download Kvasir-SEG and pass the folder that contains `images/` and `masks/` as the data root (the script also looks one or two levels down). We use the 880/120 split of Jha *et al.* (IEEE Access, 2021): put its `train.txt` and `val.txt` in the data folder or its parent. If they are missing, a fixed 880/120 split (seed 2020) is generated instead.

With the default `--protocol holdout`, 10% of the 880 training images (88) are held out with seed 42 as the search-validation set. Search and epoch selection use only the remaining 792 images and these 88, and the 120 test images are used once, for the final evaluation.

## Reproducing the paper

```bash
# linear search space
bash run_all.sh /path/to/Kvasir-SEG --no-amp

# log-scaled search space (grid search and the baseline do not depend on the space)
OUT=runs_logspace METHODS="woa hho random" bash run_all.sh /path/to/Kvasir-SEG --no-amp --space paper

python summarize.py
python make_figures.py --runs runs_logspace --data-root /path/to/Kvasir-SEG --gpu 0
```

`run_all.sh` puts the ImageNet-pretrained runs on GPU 0 and the from-scratch runs on GPU 1. Finished runs (those with a `result.json`) are skipped when the script is restarted. Progress is written to `logs/`.

Search-space names in the code: `--space original` is the **linear** space and `--space paper` is the **log-scaled** space.

| Hyperparameter | Linear (`original`) | Log-scaled (`paper`) |
|---|---|---|
| Learning rate η | 1e-5 – 1e-2 (uniform) | 1e-5 – 1e-2 (log-uniform) |
| Weight decay λ | 1e-6 – 1e-1 (uniform) | 1e-6 – 1e-3 (log-uniform) |
| Focal weight w | 0.1 – 0.9 | 0.1 – 0.9 |
| Focal γ | 1.0 – 3.0 | 1.0 – 5.0 |
| Aug. probability P_A | 0.1 – 0.9 | 0.0 – 1.0 |

Grid search uses a fixed 96-point grid (η ∈ {1e-4, 5e-4, 1e-3}, λ ∈ {1e-4, 1e-2}, w ∈ {0.25, 0.75}, γ ∈ {1.5, 2.5}, P_A ∈ {0.25, 0.5, 0.75, 0.9}), from which 92 points are sampled. The manual baseline is η = λ = 1e-4, w = 0.5, γ = 2, P_A = 0.5.

## Main options (`python polyp_hpo.py -h`)

| Option | Default | Meaning |
|---|---|---|
| `--method` | (required) | `baseline`, `grid`, `random`, `woa` or `hho` |
| `--pretrained 1/0` | 1 | ImageNet-pretrained or randomly initialized ResNet-34 encoder |
| `--space original/paper` | original | linear or log-scaled search space |
| `--seeds` | 0 1 2 | seeds for the 40-epoch final runs |
| `--budget` | 92 | evaluations for grid and random search |
| `--pop` / `--iters` | 10 / 4 | WOA/HHO population size and iterations |
| `--search-seed` | 42 | seed of the search itself |
| `--no-amp` | off | full FP32 precision (used for all results in the paper) |

## Outputs

Each run writes `runs/<method>_<pre|scratch>_holdout/`:

- `epoch_log.csv`: every epoch of every search candidate and of every final run;
- `result.json`: selected hyperparameters, number of evaluations, search and total time, per-seed test metrics, mean ± std, and the full search history;
- `model_seed{N}.pth`: best-epoch weights of each final run.

Small differences between repeated runs can remain because some cuDNN kernels are non-deterministic.
