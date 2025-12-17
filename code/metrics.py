import torch
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torchmetrics.image.fid import FrechetInceptionDistance
import lpips


class MetricsComputer:
    def __init__(self, lpips_model_path: str, device = 'cuda'):
        self.lpips = lpips.LPIPS(model_path=lpips_model_path).to(device)
        self.device = device
        self.fid_metric = FrechetInceptionDistance(normalize=True).to(self.device)
        self.ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)


    def compute_mae(self, pred, target):
        """
        计算平均绝对误差 (Mean Absolute Error)
        Args:
            pred: Predicted images, shape [B, C, H, W], range [0, 1]
            target: Target images, shape [B, C, H, W], range [0, 1]
        Returns:
            MAE value
        """
        return torch.mean(torch.abs(pred - target)).item()
    

    def compute_psnr(self, pred, target):
        """
        计算峰值信噪比 (Peak Signal-to-Noise Ratio)
        Args:
            pred: Predicted images, shape [B, C, H, W], range [0, 1]
            target: Target images, shape [B, C, H, W], range [0, 1]
        Returns:
            PSNR value (average over batch)
        """
        # 计算每个样本的 MSE，保持 batch 维度
        mse_per_sample = torch.mean((pred - target) ** 2, dim=[1, 2, 3])
        # 避免 log(0)
        mse_per_sample = torch.clamp(mse_per_sample, min=1e-10)
        # 计算每个样本的 PSNR
        psnr_per_sample = 20 * torch.log10(1.0 / torch.sqrt(mse_per_sample))
        # 返回 batch 平均
        return psnr_per_sample.mean().item()
    

    def compute_ssim(self, pred, target):
        """
        计算结构相似性指数 (Structural Similarity Index)
        Args:
            pred: Predicted images, shape [B, C, H, W], range [0, 1]
            target: Target images, shape [B, C, H, W], range [0, 1]
        Returns:
            SSIM value
        """
        self.ssim_metric.reset()
        ssim_value = self.ssim_metric(pred.to(self.device), target.to(self.device))
        
        return ssim_value.item()
    

    def compute_lpips(self, pred, target):
        """
        计算感知图像补丁相似性 (Learned Perceptual Image Patch Similarity)
        Args:
            pred: Predicted images, shape [B, C, H, W], range [-1, 1]
            target: Target images, shape [B, C, H, W], range [-1, 1]
        Returns:
            LPIPS value
        """
        # LPIPS expects 3-channel images
        if pred.shape[1] == 1:
            pred = pred.repeat(1, 3, 1, 1)
            target = target.repeat(1, 3, 1, 1)

        with torch.no_grad():
            lpips_scores = self.lpips(
                pred.to(self.device), 
                target.to(self.device)
            )

        return lpips_scores.mean().item()
    

    def compute_fid(self, pred, target):
        """
        计算Fréchet Inception Distance (FID)
        Args:
            pred: Predicted images, shape [B, C, H, W]
            target: Target images, shape [B, C, H, W]
        Returns:
            FID score
        """
        # FID uses InceptionV3 which expects 3-channel images
        if pred.shape[1] == 1:
            pred = pred.repeat(1, 3, 1, 1)
            target = target.repeat(1, 3, 1, 1)
        
        self.fid_metric.reset()
        self.fid_metric.update(pred.to(self.device), real=False)
        self.fid_metric.update(target.to(self.device), real=True)
        fid_score = self.fid_metric.compute().item()
        return fid_score
        

    def __call__(self, pred, target):
        scores = {}

        pred_images = pred.to(self.device)
        target_images = target.to(self.device)

        # Denormalize from [-1, 1] to [0, 1]
        pred_denorm = (pred_images + 1.0) / 2.0
        target_denorm = (target_images + 1.0) / 2.0

        scores['MAE'] = self.compute_mae(pred_denorm, target_denorm)
        scores['PSNR'] = self.compute_psnr(pred_denorm, target_denorm)
        scores['SSIM'] = self.compute_ssim(pred_denorm, target_denorm)
        scores['LPIPS'] = self.compute_lpips(pred, target)
        scores['FID'] = self.compute_fid(pred_denorm, target_denorm)

        return scores