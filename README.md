# Iterative Physics-Informed Corrections (IterCorr)

![IterCorr overview](figures/diagram.png)

This repository contains the code for IterCorr.

## Abstract

Conventional single-stage physics-informed neural solvers approximate solutions to partial differential equations (PDEs) by directly optimizing a neural representation of the solution field. For challenging PDEs, however, this direct optimization can be difficult. We introduce Iterative Physics-informed Corrections (IterCorr), which constructs the solution through a sequence of refinement stages. At each stage, a corrector predicts an additive update conditioned on the current solution estimate and is trained using the governing residual. To regularize correction learning, we introduce annealed perturbations to the current solution estimate. Across four PDE benchmarks and four neural backbones, IterCorr achieves lower mean relative $L_2$ errors than single-stage physics-informed baselines trained with the same number of gradient updates. Ablation studies identify iterative corrections as the primary source of the improvement, with annealed perturbations providing additional regularization benefits.

## Demo

See [demo_poisson_fno.ipynb](demo_poisson_fno.ipynb) for a self-contained IterCorr demo on the Poisson equation with an FNO backbone.

## Installation

The code was tested with Python 3.11 and JAX 0.5.0 with CUDA 12. Install JAX for your platform first (see the [JAX installation guide](https://jax.readthedocs.io/en/latest/installation.html)), then the remaining dependencies:

```
pip install --upgrade pip
pip install --upgrade "jax[cuda12]==0.5.0"
pip install flax optax ml_collections wandb numpy scipy einops torch
```

`torch` is only used to read the Darcy dataset (`data/darcy2d_s64.pt`).

Clone the repository:

```
git clone https://github.com/VivianWu2021/IterCorr.git
cd IterCorr
```

Training curves are logged to [Weights & Biases](https://wandb.ai). To run without a wandb account, set

```
export WANDB_MODE=disabled
```

## Repository structure

```
src/        neural backbones (FNO, U-Net, CViT, MLP) and shared utilities
poisson/    2-D Poisson equation
darcy/      2-D Darcy flow
kdv/        Korteweg-de Vries equation
ks/         Kuramoto-Sivashinsky equation
data/       Darcy dataset
demo_poisson_fno.ipynb   self-contained IterCorr demo (Poisson + FNO)
```

Each PDE folder has the same layout: `configs/` (one config per backbone), `pde.py` (PDE residual, losses and reference solution), `trainer_*.py` (training loop) and one entry script per backbone, `train_{fno,unet,cvit,mlp}.py`.

## Experiments

For example, run Poisson with the FNO backbone:

```bash
python poisson/train_fno.py --gpu 0 --modes sd sd_no_noise baseline --seeds 0 1 2
```

Replace `poisson` with `darcy`, `kdv`, or `ks` to select another PDE, and `fno` with `unet`, `cvit`, or `mlp` to select another backbone. All these training scripts accept the same arguments:

- `--gpu`: index of the GPU to use (default `0`).
- `--modes`: `sd` is IterCorr, `sd_no_noise` is IterCorr without the Gaussian random field perturbation ($\sigma_m = 0$), and `baseline` trains the same backbone directly on the PDE residual without iterative corrections.
- `--seeds`: one run per seed; the script prints the mean and standard deviation of the relative $L_2$ error over seeds at the end.
- `--save_dir`: directory for saving results as `.npz` files (default `results/<pde>_all/`).

Hyperparameters are set in `<pde>/configs/<backbone>.py`.

| Benchmark | Directory | Notes |
|---|---|---|
| Poisson | `poisson/` | Analytical reference solution. |
| Darcy flow | `darcy/` | Dataset included in `data/darcy2d_s64.pt`. |
| Korteweg–de Vries | `kdv/` | Two-phase temporal curriculum; ETDRK4 reference solver in `kdv/pde.py`. |
| Kuramoto–Sivashinsky | `ks/` | 16 time windows with coarse-to-fine training; ETDRK4 reference solver in `ks/pde.py`. |

### Additional experiments

Wall-clock benchmarks:

```bash
python poisson/benchmark_walltime.py
python darcy/benchmark_walltime.py
```

KS single-resolution ablation (fine grid only):

```bash
python ks/train_single_res.py --model fno --gpu 0
```

## License

This project is released under the [MIT License](LICENSE).
