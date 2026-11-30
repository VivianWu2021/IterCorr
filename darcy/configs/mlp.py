import os

import ml_collections


_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def get_config(mode='sd'):
    config = ml_collections.ConfigDict()

    config.seed = 42

    config.wandb = ml_collections.ConfigDict()
    config.wandb.project = 'sd_pinn_darcy'
    config.wandb.name = f'darcy_mlp_{mode}'

    # Data
    config.data_path = os.path.join(_ROOT, 'data', 'darcy2d_s64.pt')

    # Grid
    config.nx = 128
    config.ny = 128
    # FourierMlp (via MlpAdapter) takes (B, H, W, 1) — field only, no grid channels
    config.x_dim = [1, config.nx, config.ny, 1]
    config.use_grid_coords = False

    # Training loop
    config.T = 40
    config.K = 2000
    config.lambda_u = 1e-4

    # Sigma schedule
    config.sigma_min = 0.0
    config.sigma_max = 1e-4

    # Optimiser — exponential decay (framework darcy values)
    config.lr = ml_collections.ConfigDict()
    config.lr.initial = 3e-4
    config.lr.transition_steps = 10000
    config.lr.decay_rate = 0.95
    config.optim = ml_collections.ConfigDict()
    config.optim.weight_decay = 1e-5
    config.optim.clip_norm = 1.0

    # MlpAdapter coordinate grid — Dirichlet BC on [0,1]^2, include endpoints
    config.mlp_dim0 = ml_collections.ConfigDict()
    config.mlp_dim0.start = 0.0
    config.mlp_dim0.end = 1.0
    config.mlp_dim0.n = config.nx
    config.mlp_dim0.endpoint = True

    config.mlp_dim1 = ml_collections.ConfigDict()
    config.mlp_dim1.start = 0.0
    config.mlp_dim1.end = 1.0
    config.mlp_dim1.n = config.ny
    config.mlp_dim1.endpoint = True

    # Model — Fourier-feature MLP (from darcy_finite_difference notebook)
    config.model = ml_collections.ConfigDict()
    config.model.num_layers = 4
    config.model.hidden_dim = 256
    config.model.out_dim = 1
    config.model.embed_scale = 5.0
    config.model.embed_dim = 256
    config.model.grid_size = config.nx     # H for output_scale = 50*(nx**0.3)
    config.model.output_scale = True

    return config
