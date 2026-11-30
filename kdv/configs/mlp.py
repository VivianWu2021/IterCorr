import ml_collections


def get_config(mode='sd'):
    """
    Config for KdV + Fourier-feature MLP.

    Kept consistent with kdv/configs/cvit.py for all shared hyperparameters
    (two-phase curriculum, sigma schedules, causal weighting, ScalePINN-free
    loss, warmup+phase2 optimiser). The only MLP-specific deviations are:
      - coordinates are fed to the MLP normalised to [0,1]^2 (handled in
        kdv/trainer_mlp.py); the KdV residual still uses physical T and L;
      - embed_scale=5.0 for the Fourier feature embedding.
    No output scaling (output_scale=False), matching FNO on KdV.

    Args:
        mode: 'sd' | 'sd_no_noise' | 'baseline'
    """
    config = ml_collections.ConfigDict()

    config.seed = 1
    config.training_type = mode

    config.wandb = ml_collections.ConfigDict()
    config.wandb.project = 'sd_pinn_kdv'
    config.wandb.name = f'kdv_mlp_{mode}'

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
    # MLP (via MlpAdapter) takes 1 channel (field only); init with phase-2 shape
    config.x_dim = [1, config.nt, config.nx, 1]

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

    # Optimiser — warmup + exponential decay for phase 1, reset for phase 2
    config.lr = ml_collections.ConfigDict()
    config.lr.init_value = 0.0
    config.lr.peak_value = 1e-3
    config.lr.end_value = 1e-6
    config.lr.warmup_steps = 5000
    config.lr.transition_steps = 5000
    config.lr.decay_rate = 0.95
    config.lr.phase2_init = 1e-3   # lr_init used when resetting optimizer for phase 2

    config.optim = ml_collections.ConfigDict()
    config.optim.clip_norm = 1.0
    config.optim.weight_decay = 1e-5

    # Model — Fourier-feature MLP (coords fed normalised to [0,1]^2)
    # output_scale=True: divide output by 50*(nt**0.3) so the
    # initial delta is small and the u1 accumulation stays gentle/stable.
    config.model = ml_collections.ConfigDict()
    config.model.num_layers = 4
    config.model.hidden_dim = 256
    config.model.out_dim = 1
    config.model.embed_scale = 15.0
    config.model.embed_dim = 256
    config.model.grid_size = config.nt      # divisor 50*(nt**0.3)
    config.model.output_scale = True

    return config
