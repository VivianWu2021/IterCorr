import ml_collections


def get_config(mode):
    """
    Config for Poisson + FNO.

    Args:
        mode: 'sd' | 'sd_no_noise' | 'baseline'
    """
    config = ml_collections.ConfigDict()

    config.seed = 42

    config.wandb = ml_collections.ConfigDict()
    config.wandb.project = 'sd_pinn_poisson'
    config.wandb.name = f'poisson_fno_{mode}'

    # Grid
    config.nx = 128
    config.ny = 128
    config.x_dim = [1, config.nx, config.ny, 3]  # field + x-grid + y-grid
    config.use_grid_coords = True

    # Training loop
    config.T = 40
    config.K = 2000
    config.lambda_u = 1e-2

    # Sigma schedule
    config.sigma_min = 0.0
    config.sigma_max = 1e-4

    # Optimiser
    config.lr = ml_collections.ConfigDict()
    config.lr.initial = 1e-3
    config.lr.transition_steps = 5000
    config.lr.decay_rate = 0.9
    config.optim = ml_collections.ConfigDict()
    config.optim.weight_decay = 1e-5
    config.optim.clip_norm = 1.0

    # Model
    config.model = ml_collections.ConfigDict()
    config.model.modes1 = 40
    config.model.modes2 = 40
    config.model.width = 64
    config.model.n_layers = 4
    config.model.in_channels = 3
    config.model.out_channels = 1
    config.model.output_scale = False

    return config
