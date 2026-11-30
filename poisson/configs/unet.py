import ml_collections


def get_config(mode):
    """
    Config for Poisson + FourierUNet.

    Args:
        mode: 'sd' | 'sd_no_noise' | 'baseline'
    """
    config = ml_collections.ConfigDict()

    config.seed = 42

    config.wandb = ml_collections.ConfigDict()
    config.wandb.project = 'sd_pinn_poisson'
    config.wandb.name = f'poisson_unet_{mode}'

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
    config.lr.initial = 1e-4
    config.lr.transition_steps = 5000
    config.lr.decay_rate = 0.9
    config.optim = ml_collections.ConfigDict()
    config.optim.weight_decay = 1e-5
    config.optim.clip_norm = 1.0

    # Model
    config.model = ml_collections.ConfigDict()
    config.model.out_channels = 1
    config.model.hidden_channels = 32
    config.model.ch_mults = (1, 2, 2, 4)
    config.model.is_attn = (False, False, False, False)
    config.model.mid_attn = False
    config.model.n_blocks = 2
    config.model.modes1 = 32
    config.model.modes2 = 32
    config.model.n_fourier_layers = 2
    config.model.mode_scaling = True
    config.model.norm = False
    config.model.n_groups = 1

    return config
