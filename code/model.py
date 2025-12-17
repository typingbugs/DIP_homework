from torch import nn
from unet_convnext import Unet
from diffusion import Diff


def init_model(model_args, device='cpu'):
    # 创建UNet模型
    # UNet输入通道数：y_cond(1) + y_noisy(1) = 2（灰度图）
    # 使用与训练时相同的配置：4层下采样 (1, 2, 4, 8)
    model = Unet(
        dim=64,
        dim_mults=(1, 2, 4, 8),  # 必须与训练时一致
        channels=2,  # 条件图像(灰度) + 噪声图像(灰度)
        out_dim=1    # 输出预测的噪声（灰度）
    )

    # 创建扩散模型
    diffusion = Diff(
        model=model,
        n_timestep=model_args.time_steps,
        cosine_s=8e-3,
        loss_fn=nn.L1Loss()
    )

    return diffusion