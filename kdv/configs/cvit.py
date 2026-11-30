import ml_collections


def get_config(mode='sd'):
    """
    Config for KdV + CViT.

    Args:
        mode: 'sd' | 'sd_no_noise' | 'baseline'
    """
    config = ml_collections.ConfigDict()

    config.seed = 1
    config.training_type = mode

    config.wandb = ml_collections.ConfigDict()
    config.wandb.project = 'sd_pinn_kdv'
    config.wandb.name = f'kdv_cvit_{mode}'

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
    # CVit takes 1 channel (no grid concat); init with phase-2 shape
    config.x_dim = [1, config.nt, config.nx, 1]

    # Sigma schedules
    config.T_sigmas = 120      # phase-2 sigma steps (T=100 in notebook)
    config.T_sigmas_p1 = 20   # phase-1 sigma steps (hardcoded 20 in notebook)
    config.K = 2000
    config.sigma_min = 0.0
    config.sigma_max = 1e-4

    # Causal weighting
    config.tol = 2.0
    config.num_group = 5

    # Loss weights
    config.lambda_u = 1e-7
    config.lambda_ic = 1e4

    # Optimiser — warmup + exponential decay for phase 1
    config.lr = ml_collections.ConfigDict()
    config.lr.init_value = 0.0
    config.lr.peak_value = 1e-4
    config.lr.end_value = 1e-6
    config.lr.warmup_steps = 5000
    config.lr.transition_steps = 5000
    config.lr.decay_rate = 0.95
    config.lr.phase2_init = 1e-4   # lr_init used when resetting optimizer for phase 2

    config.optim = ml_collections.ConfigDict()
    config.optim.clip_norm = 1.0
    config.optim.weight_decay = 1e-5

    # CVit model — matches notebook get_config()
    config.model = ml_collections.ConfigDict()
    config.model.patch_size = (8, 8)
    config.model.grid_size = (128, 128)
    config.model.latent_dim = 256
    config.model.emb_dim = 192
    config.model.depth = 6
    config.model.num_heads = 12
    config.model.dec_emb_dim = 512
    config.model.dec_num_heads = 8
    config.model.dec_depth = 1
    config.model.num_mlp_layers = 2
    config.model.mlp_ratio = 3
    config.model.out_dim = 1
    
    # for sd
    config.model.output_scale = True
    config.model.out_scale_dim = 1

    return config
