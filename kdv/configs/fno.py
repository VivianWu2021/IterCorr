import ml_collections


def get_config(mode='sd'):
    """
    Config for KdV + FNO.

    Args:
        mode: 'sd' | 'sd_no_noise' | 'baseline'
    """
    config = ml_collections.ConfigDict()

    config.seed = 42
    config.training_type = mode

    config.wandb = ml_collections.ConfigDict()
    config.wandb.project = 'sd_pinn_kdv'
    config.wandb.name = f'kdv_fno_{mode}'

    # PDE parameters
    config.x0 = -1.0
    config.x1 = 1.0
    config.eta = 1.0
    config.mu = 0.022
    config.t_interval = 1.0   # full domain [0, 1]
    config.T_phase1 = 0.5     # phase-1 domain [0, 0.5]

    # Grid
    config.nt = 251            # time points for phase 2 ([0, 1.0])
    config.nt_phase1 = 126     # time points for phase 1 ([0, 0.5])
    config.nx = 256
    config.x_dim = [1, config.nt, config.nx, 3]        # used for model init

    # Sigma schedules
    config.T_sigmas = 120      # sigma steps for phase 2
    config.T_sigmas_p1 = 20   # sigma steps for phase 1
    config.K = 2000            # inner steps per sigma (phase-2 first sigma: K*10)
    config.sigma_min = 0.0
    config.sigma_max = 1e-4

    # Causal weighting
    config.tol = 2.0
    config.num_group = 5

    # Loss weights
    config.lambda_u = 1e-7
    config.lambda_ic = 1e4

    # Optimiser
    config.lr = ml_collections.ConfigDict()
    config.lr.initial = 3e-4
    config.lr.transition_steps = 5000
    config.lr.decay_rate = 0.95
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

    return config
