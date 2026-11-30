import os

import ml_collections


_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def get_config(mode='sd'):
    config = ml_collections.ConfigDict()

    config.seed = 42

    config.wandb = ml_collections.ConfigDict()
    config.wandb.project = 'sd_pinn_darcy'
    config.wandb.name = f'darcy_fno_{mode}'

    # Data
    config.data_path = os.path.join(_ROOT, 'data', 'darcy2d_s64.pt')

    # Grid
    config.nx = 128
    config.ny = 128
    config.x_dim = [1, config.nx, config.ny, 3]   # field + x-grid + y-grid
    config.use_grid_coords = True

    # Training loop
    config.T = 40
    config.K = 2000
    config.lambda_u = 1e-7

    # Sigma schedule
    config.sigma_min = 0.0
    config.sigma_max = 1e-4

    # Optimiser
    config.lr = ml_collections.ConfigDict()
    config.lr.initial = 3e-4
    config.lr.transition_steps = 5000
    config.lr.decay_rate = 0.9
    config.optim = ml_collections.ConfigDict()
    config.optim.weight_decay = 1e-5
    config.optim.clip_norm = 1.0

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
