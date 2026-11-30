"""
Poisson wall-clock benchmark: FNO × UNet × CViT × MLP  ×  MODES.
wandb is disabled (WANDB_MODE=disabled).

Each (model, mode) runs in its own fresh subprocess, so per-process JAX caches
(op-by-op compile of model init, GRF sampling, ...) never carry over from one
run to the next and `total` / `compile` are cold-start for every run.

Reports per run (seconds):
    total : end-to-end train() call (incl. JIT compile, wandb init/finish)
    loop  : training loop only (excl. compile; incl. eval + outer updates)
    + compile / step / eval / outer breakdown and ms_per_step

Run:
    python poisson/benchmark_walltime.py                          # full sweep (driver)
    python poisson/benchmark_walltime.py --T 2 --K 201 --save_dir /tmp/smoke   # smoke test
    python poisson/benchmark_walltime.py --model fno --mode sd    # one run (what the driver calls)
"""

import os, sys, time, argparse, subprocess
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
sys.path.insert(0, _ROOT)

# ------------------------------------------------------------------ #
#  Settings — edit here                                               #
# ------------------------------------------------------------------ #
gpu      = '0'
seed     = 0          # default seed; pass --seed to use another
save_dir = os.path.join(_ROOT, 'results', 'poisson_walltime')

MODELS = ['fno', 'unet', 'cvit', 'mlp']
MODES  = ['sd', 'baseline'] # 'sd', 'sd_no_noise', 'baseline'
# ------------------------------------------------------------------ #

parser = argparse.ArgumentParser()
parser.add_argument('--model', default=None, help='run a single model (worker mode)')
parser.add_argument('--mode', default=None, help='run a single mode (worker mode)')
parser.add_argument('--T', type=int, default=None, help='override config.T (smoke test)')
parser.add_argument('--K', type=int, default=None, help='override config.K (smoke test)')
parser.add_argument('--save_dir', default=save_dir)
parser.add_argument('--gpu', default=gpu)
parser.add_argument('--seed', type=int, default=seed)
args = parser.parse_args()
save_dir, gpu, seed = args.save_dir, args.gpu, args.seed
os.makedirs(save_dir, exist_ok=True)

# must be set before JAX / wandb are imported (inherited by the subprocesses)
os.environ['CUDA_DEVICE_ORDER']             = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES']          = gpu
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ['WANDB_MODE']                    = 'disabled'


TIME_KEYS = ['total', 'loop', 'compile', 'step', 'eval', 'outer', 'ms_per_step']


def run_one(model_name, mode):
    """Worker: train one (model, mode) in this process and save an npz."""
    import importlib
    import numpy as np

    import jax
    jax.config.update('jax_enable_x64', True)

    import jax.numpy as jnp
    from src import FNO2d, FourierUNet, CVit, CVitAdapter, FourierMlp, MlpAdapter
    from poisson import pde
    from poisson.trainer import train

    def build_model(model_name, config):
        if model_name == 'fno':
            return FNO2d(**config.model)
        elif model_name == 'unet':
            return FourierUNet(**config.model)
        elif model_name == 'cvit':
            cvit = CVit(**config.model)
            d0, d1 = config.cvit_dim0, config.cvit_dim1
            xs = jnp.linspace(d0.start, d0.end, d0.n, endpoint=d0.endpoint)
            ys = jnp.linspace(d1.start, d1.end, d1.n, endpoint=d1.endpoint)
            return CVitAdapter(cvit, xs=xs, ys=ys)
        elif model_name == 'mlp':
            mlp = FourierMlp(**config.model)
            d0, d1 = config.mlp_dim0, config.mlp_dim1
            xs = jnp.linspace(d0.start, d0.end, d0.n, endpoint=d0.endpoint)
            ys = jnp.linspace(d1.start, d1.end, d1.n, endpoint=d1.endpoint)
            return MlpAdapter(mlp, xs=xs, ys=ys)
        else:
            raise ValueError(f'Unknown model: {model_name!r}')

    print(f'\n{"=" * 60}')
    print(f'  {model_name.upper()} | {mode} | seed={seed}')
    print(f'{"=" * 60}', flush=True)

    config_module = importlib.import_module(f'poisson.configs.{model_name}')
    config = config_module.get_config(mode)
    config.seed = seed
    config.wandb.name = f'poisson_{model_name}_{mode}_seed{seed}'
    if args.T is not None:
        config.T = args.T
    if args.K is not None:
        config.K = args.K

    pde_data = pde.setup(config)
    model = build_model(model_name, config)
    timing = {}
    t0 = time.perf_counter()
    u_pred, loss_log, error_log = train(config, model, pde_data, mode,
                                        timing=timing)
    timing['total'] = time.perf_counter() - t0

    final_error = float(error_log[-1])
    print(f'  → final error: {final_error:.4e}')
    print(f'  → total {timing["total"]:.1f}s | loop {timing["loop"]:.1f}s | '
          f'compile {timing["compile"]:.1f}s | '
          f'{timing["ms_per_step"]:.2f} ms/step')

    save_path = os.path.join(save_dir, f'{model_name}_{mode}_seed{seed}.npz')
    np.savez(save_path,
             u_pred=u_pred,
             loss_log=np.array(loss_log),
             error_log=np.array(error_log),
             **{f't_{k}': v for k, v in timing.items()})
    print(f'  Saved to {save_path}', flush=True)


def drive():
    """Driver: launch every (model, mode) in a fresh subprocess, then summarise."""
    import numpy as np

    fwd = ['--save_dir', save_dir, '--gpu', gpu, '--seed', str(seed)]
    if args.T is not None:
        fwd += ['--T', str(args.T)]
    if args.K is not None:
        fwd += ['--K', str(args.K)]

    failed = []
    for model_name in MODELS:
        for mode in MODES:
            cmd = [sys.executable, os.path.abspath(__file__),
                   '--model', model_name, '--mode', mode] + fwd
            ret = subprocess.run(cmd).returncode
            if ret != 0:
                print(f'  !! {model_name} | {mode} failed (exit code {ret})', flush=True)
                failed.append((model_name, mode))

    print(f'\n{"=" * 100}')
    print(f'  Summary  (seed={seed}, GPU {gpu}, wall clock in seconds, one process per run)')
    print(f'{"=" * 100}')
    print(f'{"model":>6}  {"mode":>10}  {"final_error":>12}  {"total":>8}  {"loop":>8}  '
          f'{"compile":>8}  {"step":>8}  {"eval":>8}  {"outer":>8}  {"ms/step":>8}')
    for model_name in MODELS:
        for mode in MODES:
            if (model_name, mode) in failed:
                print(f'{model_name:>6}  {mode:>10}  FAILED')
                continue
            d = np.load(os.path.join(save_dir, f'{model_name}_{mode}_seed{seed}.npz'))
            t = {k: float(d[f't_{k}']) for k in TIME_KEYS}
            err = float(d['error_log'][-1])
            print(f'{model_name:>6}  {mode:>10}  {err:>12.4e}  {t["total"]:>8.1f}  '
                  f'{t["loop"]:>8.1f}  {t["compile"]:>8.1f}  {t["step"]:>8.1f}  '
                  f'{t["eval"]:>8.1f}  {t["outer"]:>8.2f}  {t["ms_per_step"]:>8.3f}')


if __name__ == '__main__':
    if (args.model is None) != (args.mode is None):
        parser.error('--model and --mode must be given together')
    if args.model is not None:
        run_one(args.model, args.mode)
    else:
        drive()
