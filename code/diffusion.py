import numpy as np
import torch
import torch.nn as nn
import math

from functools import partial
from inspect import isfunction
from tqdm import tqdm

def make_beta_schedule(n_timestep, cosine_s = 8e-3):
    timesteps = torch.arange(n_timestep + 1, dtype=torch.float64) / n_timestep + cosine_s
    alphas = timesteps / (1 + cosine_s) * math.pi / 2
    alphas = torch.cos(alphas).pow(2)
    alphas = alphas / alphas[0]
    betas = 1 - alphas[1:] / alphas[:-1]
    betas = betas.clamp(max=0.999)
    return betas

def extract(a, t, x_shape=(1,1,1,1)):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))

def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d

class Diff(nn.Module):
    def __init__(self, model, n_timestep, cosine_s, loss_fn, **kwargs):
        super(Diff, self).__init__(**kwargs)

        self.denoise_fn = model
        self.n_timestep = n_timestep
        self.cosine_s = cosine_s
        self.loss_fn = loss_fn
        
        # 预先注册所有 buffer（初始为空，后续会被填充）
        self.register_buffer('gammas', None)
        self.register_buffer('sqrt_recip_gammas', None)
        self.register_buffer('sqrt_recipm1_gammas', None)
        self.register_buffer('posterior_log_variance_clipped', None)
        self.register_buffer('posterior_mean_coef1', None)
        self.register_buffer('posterior_mean_coef2', None)

    def set_new_noise_schedule(self, device):
        to_torch = partial(torch.tensor, dtype= torch.float32, device = device)
        betas = make_beta_schedule(self.n_timestep, self.cosine_s)
        betas = betas.detach().cpu().numpy() if isinstance(
            betas, torch.Tensor) else betas
        alphas = 1. - betas

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        
        gammas = np.cumprod(alphas, axis=0)
        gammas_prev = np.append(1., gammas[:-1])

        # 使用 register_buffer 的方式更新，确保 DDP 能正确同步
        self.gammas = to_torch(gammas)
        self.sqrt_recip_gammas = to_torch(np.sqrt(1. / gammas))
        self.sqrt_recipm1_gammas = to_torch(np.sqrt(1. / gammas - 1))

        posterior_variance = betas * (1. - gammas_prev) / (1. - gammas)
        self.posterior_log_variance_clipped = to_torch(np.log(np.maximum(posterior_variance, 1e-20)))
        self.posterior_mean_coef1 = to_torch(betas * np.sqrt(gammas_prev) / (1. - gammas))
        self.posterior_mean_coef2 = to_torch((1. - gammas_prev) * np.sqrt(alphas) / (1. - gammas))

    def predict_start_from_noise(self, y_t, t, noise):
        return (
            extract(self.sqrt_recip_gammas, t, y_t.shape) * y_t -
            extract(self.sqrt_recipm1_gammas, t, y_t.shape) * noise
        )

    def q_posterior(self, y_0_hat, y_t, t):
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, y_t.shape) * y_0_hat +
            extract(self.posterior_mean_coef2, t, y_t.shape) * y_t
        )
        posterior_log_variance_clipped = extract(self.posterior_log_variance_clipped, t, y_t.shape)
        return posterior_mean, posterior_log_variance_clipped

    def p_mean_variance(self, y_t, t, clip_denoised: bool, y_cond=None):
        noise_level = extract(self.gammas, t, x_shape=(1, 1)).to(y_t.device)
        y_0_hat = self.predict_start_from_noise(
                y_t, t=t, noise=self.denoise_fn(torch.cat([y_cond, y_t], dim=1), noise_level))

        if clip_denoised:
            y_0_hat.clamp_(-1., 1.)

        model_mean, posterior_log_variance = self.q_posterior(
            y_0_hat=y_0_hat, y_t=y_t, t=t)
        return model_mean, posterior_log_variance

    def q_sample(self, y_0, sample_gammas, noise=None):
        noise = default(noise, lambda: torch.randn_like(y_0))
        return (
            sample_gammas.sqrt() * y_0 +
            (1 - sample_gammas).sqrt() * noise
        )

    @torch.no_grad()
    def p_sample(self, y_t, t, clip_denoised=True, y_cond=None):
        model_mean, model_log_variance = self.p_mean_variance(
            y_t=y_t, t=t, clip_denoised=clip_denoised, y_cond=y_cond)
        noise = torch.randn_like(y_t) if any(t>0) else torch.zeros_like(y_t)
        return model_mean + noise * (0.5 * model_log_variance).exp()

    @torch.no_grad()
    def restoration(self, y_cond, y_t=None, y_0=None, mask=None, sample_num=8):
        b, *_ = y_cond.shape

        assert self.num_timesteps > sample_num, 'num_timesteps must greater than sample_num'
        sample_inter = (self.num_timesteps//sample_num)

        y_t = default(y_t, lambda: torch.randn_like(y_cond))
        ret_arr = y_t
        for i in tqdm(reversed(range(0, self.num_timesteps)), desc='sampling loop time step', total=self.num_timesteps):
            t = torch.full((b,), i, device=y_cond.device, dtype=torch.long)
            y_t = self.p_sample(y_t, t, y_cond=y_cond)
            if mask is not None:
                # 严格符合论文公式(9): x_{s-1} = p_m ⊙ x^{unknown}_{s-1} + (1 - p_m)
                # 确保(1 - mask)区域（白色背景）保持为常数1
                y_t = y_t * mask + (1.0 - mask)
        return y_t, ret_arr

    def forward(self, y_0, y_cond=None, mask=None, noise=None):
        # sampling from p(gammas)
        b, *_ = y_0.shape
        t = torch.randint(1, self.num_timesteps, (b,), device=y_0.device).long()
        gamma_t1 = extract(self.gammas, t-1, x_shape=(1, 1))
        sqrt_gamma_t2 = extract(self.gammas, t, x_shape=(1, 1))
        # 在 gamma_t1 和 sqrt_gamma_t2 之间均匀采样
        sample_gammas = (gamma_t1 + torch.rand_like(gamma_t1) * (sqrt_gamma_t2 - gamma_t1)).view(b, -1)

        noise = default(noise, lambda: torch.randn_like(y_0))
        y_noisy = self.q_sample(
            y_0=y_0, sample_gammas=sample_gammas.view(-1, 1, 1, 1), noise=noise)

        if mask is not None:
            # 预测噪声
            noise_hat = self.denoise_fn(torch.cat([y_cond, y_noisy], dim=1), sample_gammas)
            # 从噪声预测图像重建 (严格符合论文公式: y_0_hat = predict_start_from_noise)
            y_0_hat = self.predict_start_from_noise(
                y_noisy, t=t, noise=noise_hat)
            # 只在mask区域计算图像空间的L1损失 (严格符合论文公式(7))
            loss = self.loss_fn(mask * y_0_hat, mask * y_0)
        else:
            noise_hat = self.denoise_fn(torch.cat([y_cond, y_noisy], dim=1), sample_gammas)
            loss = self.loss_fn(noise, noise_hat)
        return loss

