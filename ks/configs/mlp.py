import jax.numpy as jnp
import ml_collections


def get_config(mode='sd'):
    """Config for KS equation + Fourier-feature MLP with curriculum learning.

    Kept consistent with the framework (see ks/configs/fno.py) for all shared
    hyperparameters. The only MLP-specific deviations are:
      - coordinates are fed to the MLP normalised to [0,1]^2 (handled in
        ks/trainer_mlp.py); the KS residual still uses physical T and L;
      - embed_scale=5.0 for the Fourier feature embedding.
    Output scaling on (output_scale=True), matching FNO on KS.
    """
    config = ml_collections.ConfigDict()

    config.seed = 42

    config.wandb = ml_collections.ConfigDict()
    config.wandb.project = 'sd_pinn_ks'
    config.wandb.name_coarse = f'ks_mlp_coarse_{mode}'
    config.wandb.name_fine = f'ks_mlp_fine_{mode}'

    # PDE parameters
    config.alpha = 100.0 / 16.0
    config.beta = 100.0 / (16.0 ** 2)
    config.gamma = 100.0 / (16.0 ** 4)
    config.x0 = 0.0
    config.x1 = 2.0 * float(jnp.pi)
    config.t_interval = 0.05

    config.n_windows = 16

    # Grid
    config.nt = 51
    config.nx_coarse = 128
    config.nx_fine = 256
    config.nx_full = 1024
    config.nt_full = 401

    # MLP (via MlpAdapter) takes (B, nt, nx, 1) — field only, no grid channels
    config.x_dim_coarse = [1, config.nt, config.nx_coarse, 1]
    config.x_dim_fine   = [1, config.nt, config.nx_fine,   1]

    # Sigma schedule
    config.T = 32 # 32
    config.K = 2000 #2000
    config.sigma_min = 0.0
    config.sigma_max = 1e-5

    # Optimiser — exponential decay (framework / FNO KS values)
    config.lr = ml_collections.ConfigDict()
    config.lr.initial = 1e-3 # 3e-4
    config.lr.transition_steps = 5000 # 16000
    config.lr.decay_rate = 0.9 # 0.95
    config.optim = ml_collections.ConfigDict()
    config.optim.weight_decay = 0.0
    config.optim.clip_norm = 1.0

    # ScalePINN
    config.use_scale_pinn = True
    config.tau_sc = 10.0
    config.tau_alpha = 1.0
    config.gamma_sc = float(config.beta)

    # Model — Fourier-feature MLP (coords fed normalised to [0,1]^2, embed_scale=5.0)
    config.model = ml_collections.ConfigDict()
    config.model.num_layers = 4
    config.model.hidden_dim = 256
    config.model.out_dim = 1
    config.model.embed_scale = 5.0
    config.model.embed_dim = 256
    config.model.output_scale = True

    return config
