"""
Poisson training entry point — MLP.

Runs every MODES × SEEDS combination, saves one npz per run and prints the
final rel L2 (mean / std over seeds) at the end. The final error is
error_log[-1], the last test error logged during training.

Run:
    python poisson/train_mlp.py
    python poisson/train_mlp.py --gpu 1 --modes sd --seeds 0 1 2
"""

import os, sys, argparse
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
sys.path.insert(0, _ROOT)

# ------------------------------------------------------------------ #
#  Settings — edit here (or override from the command line)           #
# ------------------------------------------------------------------ #
gpu      = '0'
SEEDS    = [0]     # default seed; pass --seeds to use others
MODES    = ['sd', 'baseline']
save_dir = os.path.join(_ROOT, 'results', 'poisson_all')
# ------------------------------------------------------------------ #

_parser = argparse.ArgumentParser()
_parser.add_argument('--gpu', default=gpu)
_parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
_parser.add_argument('--modes', nargs='+', default=MODES,
                     choices=['sd', 'sd_no_noise', 'baseline'])
_parser.add_argument('--save_dir', default=save_dir)
_args = _parser.parse_args()

os.environ['CUDA_DEVICE_ORDER']             = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES']          = _args.gpu
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp

from src import FourierMlp, MlpAdapter
from poisson import pde
from poisson.configs.mlp import get_config
from poisson.trainer import train   # shared by all four backbones

os.makedirs(_args.save_dir, exist_ok=True)


def save_result(path, u_pred, loss_log, error_log):
    np.savez(path,
             u_pred=u_pred,
             loss_log=np.array(loss_log),
             error_log=np.array(error_log))
    print(f'  Saved to {path}')


summary = {}   # mode -> list of (seed, final error)

for mode in _args.modes:
    for seed in _args.seeds:
        print(f'\n{"=" * 60}')
        print(f'  MLP | {mode} | seed={seed} | gpu={_args.gpu}')
        print(f'{"=" * 60}')

        config = get_config(mode)
        config.seed = seed
        config.wandb.name = f'poisson_mlp_{mode}_seed{seed}'

        pde_data = pde.setup(config)
        d0, d1 = config.mlp_dim0, config.mlp_dim1   # query grid (periodic on [0,1]^2)
        xs = jnp.linspace(d0.start, d0.end, d0.n, endpoint=d0.endpoint)
        ys = jnp.linspace(d1.start, d1.end, d1.n, endpoint=d1.endpoint)
        model = MlpAdapter(FourierMlp(**config.model), xs=xs, ys=ys)
        u_pred, loss_log, error_log = train(config, model, pde_data, mode)

        err = float(error_log[-1])
        print(f'  Final rel L2: {err:.4e}')
        summary.setdefault(mode, []).append((seed, err))

        save_path = os.path.join(_args.save_dir, f'mlp_{mode}_seed{seed}.npz')
        save_result(save_path, u_pred, loss_log, error_log)

print(f'\n{"=" * 60}')
print('  Summary (MLP): final rel L2')
print(f'{"=" * 60}')
for mode, runs in summary.items():
    errs = np.array([e for _, e in runs])
    per_seed = '  '.join(f'{seed}: {e:.3e}' for seed, e in runs)
    print(f'{mode:>12}  mean {errs.mean():.3e}  std {errs.std():.3e}   ({per_seed})')
