import ml_collections


def get_config(mode):
    """
    Config for Poisson + Fourier-feature MLP.

    Args:
        mode: 'sd' | 'sd_no_noise' | 'baseline'
    """
    config = ml_collections.ConfigDict()

    config.seed = 42

    config.wandb = ml_collections.ConfigDict()
    config.wandb.project = 'sd_pinn_poisson'
    config.wandb.name = f'poisson_mlp_{mode}'

    # Grid
    config.nx = 128
    config.ny = 128
    # MLP (via MlpAdapter) takes (B, H, W, 1) — field only, no grid channels
    config.x_dim = [1, config.nx, config.ny, 1]
    config.use_grid_coords = False

    # Training loop
    config.T = 40
    config.K = 2000
    config.lambda_u = 1e-2

    # Sigma schedule
    config.sigma_min = 0.0
    config.sigma_max = 1e-4

    # Optimiser — exponential decay
    config.lr = ml_collections.ConfigDict()
    config.lr.initial = 1e-3
    config.lr.transition_steps = 5000
    config.lr.decay_rate = 0.9
    config.optim = ml_collections.ConfigDict()
    config.optim.weight_decay = 1e-5
    config.optim.clip_norm = 1.0

    # Query coordinate grid for MlpAdapter
    # Poisson is periodic on [0,1]^2 — exclude right endpoint on both axes
    config.mlp_dim0 = ml_collections.ConfigDict()
    config.mlp_dim0.start = 0.0
    config.mlp_dim0.end = 1.0
    config.mlp_dim0.n = config.nx
    config.mlp_dim0.endpoint = False  # periodic

    config.mlp_dim1 = ml_collections.ConfigDict()
    config.mlp_dim1.start = 0.0
    config.mlp_dim1.end = 1.0
    config.mlp_dim1.n = config.ny
    config.mlp_dim1.endpoint = False  # periodic

    # Model — Fourier-feature MLP
    # embed_scale raised (vs darcy's 5.0) for the high-frequency component
    # sin(16πx)sin(64πy)/16 of the solution; output_scale=False since the solution is O(1).
    config.model = ml_collections.ConfigDict()
    config.model.num_layers = 4
    config.model.hidden_dim = 256
    config.model.out_dim = 1
    config.model.embed_scale = 30.0
    config.model.embed_dim = 256
    config.model.grid_size = config.nx
    config.model.output_scale = False

    return config
