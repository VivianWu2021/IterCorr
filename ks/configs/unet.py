import jax.numpy as jnp
import ml_collections

from ks.pde import PAD_NT  # 52 — next multiple of 4 >= nt=51


def get_config(mode='sd'):
    """Config for KS equation + FourierUNet with curriculum learning."""
    config = ml_collections.ConfigDict()

    config.seed = 42

    config.wandb = ml_collections.ConfigDict()
    config.wandb.project = 'sd_pinn_ks_unet'
    config.wandb.name_coarse = f'ks_unet_coarse_{mode}'
    config.wandb.name_fine = f'ks_unet_fine_{mode}'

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

    # Init shapes (nt padded to PAD_NT). They only build the param tree:
    # the UNet params do not depend on the spatial resolution.
    config.x_dim_coarse = [1, PAD_NT, config.nx_coarse, 3]
    config.x_dim_fine   = [1, PAD_NT, config.nx_fine,   3]

    # Sigma schedule
    config.T = 32
    config.K = 2000
    config.sigma_min = 0.0
    config.sigma_max = 1e-5

    # Optimiser
    config.lr = ml_collections.ConfigDict()
    config.lr.initial = 1e-4 # 1e-3
    config.lr.transition_steps = 5000 # 16000
    config.lr.decay_rate = 0.9 # 0.9
    config.optim = ml_collections.ConfigDict()
    config.optim.weight_decay = 0.0
    config.optim.clip_norm = 1.0

    # ScalePINN
    config.use_scale_pinn = True
    config.tau_sc = 10.0
    config.tau_alpha = 1.0
    config.gamma_sc = float(config.beta)

    # Model — ch_mults=(1,2,4) → 2 downsamples → requires nt divisible by 4 → PAD_NT=52
    config.model = ml_collections.ConfigDict()
    config.model.out_channels = 1
    config.model.hidden_channels = 32
    config.model.ch_mults = (1, 2, 4)
    config.model.is_attn = (False, False, False)
    config.model.mid_attn = False
    config.model.n_blocks = 2
    config.model.modes1 = 16   # time Fourier modes  (≤ PAD_NT // 2 = 26)
    config.model.modes2 = 48   # space Fourier modes (≤ nx_coarse // 2 = 64)
    config.model.n_fourier_layers = 2
    config.model.mode_scaling = True
    config.model.norm = False
    config.model.n_groups = 1
    # for sd
    config.model.output_scale = True

    return config
