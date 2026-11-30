import ml_collections
from kdv.pde import PAD_NT_P2


def get_config(mode='sd'):
    """
    Config for KdV + UNet.

    Args:
        mode: 'sd' | 'sd_no_noise' | 'baseline'
    """
    config = ml_collections.ConfigDict()

    config.seed = 42
    config.training_type = mode

    config.wandb = ml_collections.ConfigDict()
    config.wandb.project = 'sd_pinn_kdv'
    config.wandb.name = f'kdv_unet_{mode}'

    # PDE parameters
    config.x0 = -1.0
    config.x1 = 1.0
    config.eta = 1.0
    config.mu = 0.022
    config.t_interval = 1.0
    config.T_phase1 = 0.5

    # Grid
    config.nt = 251
    config.nt_phase1 = 126
    config.nx = 256
    # Model initialised with phase-2 padded size: (1, PAD_NT_P2, nx, 3)
    config.x_dim = [1, PAD_NT_P2, config.nx, 3]

    # Sigma schedules
    config.T_sigmas = 120      # phase-2 sigma steps
    config.T_sigmas_p1 = 20    # phase-1 sigma steps
    config.K = 2000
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
    config.lr.initial = 1e-4
    config.lr.transition_steps = 5000
    config.lr.decay_rate = 0.9
    config.optim = ml_collections.ConfigDict()
    config.optim.weight_decay = 1e-5
    config.optim.clip_norm = 1.0

    # Model — ch_mults=(1,2,4): 2 downsamples → divisor=4
    #   126 → pad to 128 (128%4==0), 251 → pad to 256 (256%4==0)
    config.model = ml_collections.ConfigDict()
    config.model.out_channels = 1
    config.model.hidden_channels = 32
    config.model.ch_mults = (1, 2, 4)
    config.model.is_attn = (False, False, False)
    config.model.mid_attn = False
    config.model.n_blocks = 2
    config.model.modes1 = 40    # time-dim modes (≤ PAD_NT_P1//2 = 64)
    config.model.modes2 = 64    # space-dim modes (≤ nx//2 = 128)
    config.model.n_fourier_layers = 2
    config.model.mode_scaling = True
    config.model.norm = False
    config.model.n_groups = 1
    # config.model.output_scale = False
    
    # for sd
    config.model.output_scale = True

    return config
