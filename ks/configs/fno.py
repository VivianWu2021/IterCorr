import jax.numpy as jnp
import ml_collections


def get_config(mode='sd'):
    """Config for KS equation + FNO with curriculum learning."""
    config = ml_collections.ConfigDict()

    config.seed = 42

    # WandB — two runs: one per curriculum stage
    config.wandb = ml_collections.ConfigDict()
    config.wandb.project = 'sd_pinn_ks'
    config.wandb.name_coarse = f'ks_fno_coarse_{mode}'
    config.wandb.name_fine = f'ks_fno_fine_{mode}'

    # PDE parameters
    config.alpha = 100.0 / 16.0
    config.beta = 100.0 / (16.0 ** 2)
    config.gamma = 100.0 / (16.0 ** 4)
    config.x0 = 0.0
    config.x1 = 2.0 * float(jnp.pi)
    config.t_interval = 0.05   # duration of each time window

    # Number of time windows  (total_time / t_interval = 0.8 / 0.05 = 16)
    config.n_windows = 16

    # Grid
    config.nt = 51          # time points per window (including endpoints)
    config.nx_coarse = 128  # coarse spatial resolution
    config.nx_fine = 256    # fine spatial resolution
    config.nx_full = 1024   # full-resolution reference grid for GT solver
    config.nt_full = 401    # full-resolution time points for GT solver

    config.x_dim_coarse = [1, config.nt, config.nx_coarse, 3]
    config.x_dim_fine = [1, config.nt, config.nx_fine, 3]

    # Sigma schedule
    config.T = 32
    config.K = 2000
    config.sigma_min = 0.0
    config.sigma_max = 1e-5

    # Optimiser
    config.lr = ml_collections.ConfigDict()
    config.lr.initial = 1e-3 # 3e-4
    config.lr.transition_steps = 5000 #16000
    config.lr.decay_rate = 0.9 # 0.95
    config.optim = ml_collections.ConfigDict()
    config.optim.weight_decay = 0.0
    config.optim.clip_norm = 1.0

    # ScalePINN (optional)
    config.use_scale_pinn = True
    config.tau_sc = 10.0
    config.tau_alpha = 1.0
    config.gamma_sc = float(config.beta)  # same as beta by default

    # Model
    config.model = ml_collections.ConfigDict()
    config.model.modes1 = 40
    config.model.modes2 = 40
    config.model.width = 32
    config.model.n_layers = 4
    config.model.in_channels = 3
    config.model.out_channels = 1
    config.model.output_scale = True

    return config
