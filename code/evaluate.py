import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
import os
import argparse
import yaml
import logging
from pathlib import Path

from safetensors.torch import load_file
from model import init_model
from args import ModelArguments
from metrics import MetricsComputer


# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


class TestDataset(Dataset):
    """测试数据集 - 仅包含 eroded 和 real 图像"""
    def __init__(self, data_root, image_size=128):
        super().__init__()
        self.data_root = Path(data_root)
        self.image_size = image_size
        
        # 获取目录
        self.eroded_dir = self.data_root / 'eroded'
        self.real_dir = self.data_root / 'real'
        
        # 查找所有 eroded 图片
        eroded_files = sorted(self.eroded_dir.glob('test_*.jpg'), 
                              key=lambda x: int(x.stem.split('_')[1]))
        
        self.data = []
        for eroded_file in eroded_files:
            filename = eroded_file.name
            # real 文件名与 eroded 相同（test_*.jpg）
            real_path = self.real_dir / filename
            if real_path.exists():
                self.data.append({
                    'eroded_path': str(eroded_file),
                    'real_path': str(real_path),
                    'filename': filename
                })
        
        logger.info(f"Found {len(self.data)} test samples in {data_root}")
        
        # 变换：归一化到[-1, 1]
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        item = self.data[index]
        
        eroded_img = Image.open(item['eroded_path']).convert('L')
        real_img = Image.open(item['real_path']).convert('L')
        
        # 条件输入和目标都归一化到[-1, 1]
        eroded_tensor = self.transform(eroded_img)
        real_tensor = self.transform(real_img)
        
        # 生成 mask（eroded 图像中非黑色区域）
        mask = (eroded_tensor > -1.0).float()
        
        return {
            'y_cond': eroded_tensor,      # 侵蚀图像 (条件输入)
            'y_0': real_tensor,            # 真实图像 (目标)
            'mask': mask,
            'idx': index,
            'filename': item['filename']
        }


def load_model(checkpoint_path, model_args, device):
    """加载训练好的模型"""
    logger.info(f"Loading model from {checkpoint_path}")
    
    # 初始化模型
    diffusion = init_model(model_args, device=device)
    
    # 加载权重
    if checkpoint_path.endswith('.safetensors'):
        state_dict = load_file(checkpoint_path)
    else:
        state_dict = torch.load(checkpoint_path, map_location=device)
        if 'model' in state_dict:
            state_dict = state_dict['model']
        elif 'ema_model' in state_dict:
            state_dict = state_dict['ema_model']
    
    diffusion.load_state_dict(state_dict)
    diffusion.eval()
    
    return diffusion


def save_images(pred_images, gt_images, eroded_images, save_dir, filenames):
    """保存生成的图像"""
    pred_dir = os.path.join(save_dir, 'predictions')
    gt_dir = os.path.join(save_dir, 'ground_truth')
    eroded_dir_out = os.path.join(save_dir, 'eroded')
    
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)
    os.makedirs(eroded_dir_out, exist_ok=True)
    
    for i, filename in enumerate(filenames):
        # 从 [-1, 1] 转换到 [0, 255]
        pred_np = ((pred_images[i].squeeze().cpu().numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
        gt_np = ((gt_images[i].squeeze().cpu().numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
        eroded_np = ((eroded_images[i].squeeze().cpu().numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
        
        # 保存为 png
        base_name = os.path.splitext(filename)[0]
        Image.fromarray(pred_np, mode='L').save(os.path.join(pred_dir, f'{base_name}.png'))
        Image.fromarray(gt_np, mode='L').save(os.path.join(gt_dir, f'{base_name}.png'))
        Image.fromarray(eroded_np, mode='L').save(os.path.join(eroded_dir_out, f'{base_name}.png'))


def evaluate(args):
    """主评估函数"""
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # 加载配置
    model_args = ModelArguments(time_steps=args.time_steps)
    
    # 加载模型
    diffusion = load_model(args.checkpoint, model_args, device)
    
    # 设置噪声调度
    diffusion.set_new_noise_schedule(device)
    
    # 创建测试数据集
    test_dataset = TestDataset(
        data_root=args.test_dir,
        image_size=args.image_size
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # 初始化评估器（复用 metrics 组件）
    logger.info("Initializing MetricsComputer...")
    metrics_computer = MetricsComputer(
        lpips_model_path=args.lpips_model_path,
        device=device
    )
    
    # 存储所有指标
    all_mae = []
    all_psnr = []
    all_ssim = []
    all_lpips = []
    
    # 收集所有预测和目标用于 FID 计算
    all_predictions = []
    all_targets = []
    all_eroded = []
    all_filenames = []
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    logger.info("Starting evaluation...")
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            y_cond = batch['y_cond'].to(device)   # 侵蚀图像
            y_0 = batch['y_0'].to(device)          # 真实目标图像
            mask = batch['mask'].to(device)
            filenames = batch['filename']
            
            # 使用 diffusion model 生成修复图像
            restored, _ = diffusion.restoration(
                y_cond=y_cond,
                y_0=y_0,
                mask=mask
            )
            
            # 直接使用 MetricsComputer 的 __call__ 方法计算所有指标
            # 注意：FID 需要大量样本才有意义，这里每个 batch 计算仅作参考
            scores = metrics_computer(restored, y_0)
            
            all_mae.append(scores['MAE'])
            all_psnr.append(scores['PSNR'])
            all_ssim.append(scores['SSIM'])
            all_lpips.append(scores['LPIPS'])
            
            # 收集图像用于最终 FID 计算和保存
            all_predictions.append(restored.cpu())
            all_targets.append(y_0.cpu())
            all_eroded.append(y_cond.cpu())
            all_filenames.extend(filenames)
    
    # 合并所有 batch 的预测和目标
    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    all_eroded = torch.cat(all_eroded, dim=0)
    
    # 在整个测试集上计算 FID（更准确）
    logger.info("Computing FID on full test set...")
    final_scores = metrics_computer(all_predictions, all_targets)
    fid_value = final_scores['FID']
    
    # 保存图像
    if args.save_images:
        logger.info("Saving images...")
        save_images(
            all_predictions, all_targets, all_eroded, 
            args.output_dir, all_filenames
        )
    
    # 汇总结果
    results = {
        'MAE': float(np.mean(all_mae)),
        'MAE_std': float(np.std(all_mae)),
        'PSNR': float(np.mean(all_psnr)),
        'PSNR_std': float(np.std(all_psnr)),
        'SSIM': float(np.mean(all_ssim)),
        'SSIM_std': float(np.std(all_ssim)),
        'LPIPS': float(np.mean(all_lpips)),
        'LPIPS_std': float(np.std(all_lpips)),
        'FID': float(fid_value),
        'num_samples': len(all_filenames),
        'num_batches': len(all_mae)
    }
    
    # 打印结果
    logger.info("=" * 50)
    logger.info("Evaluation Results:")
    logger.info("=" * 50)
    logger.info(f"Number of samples: {results['num_samples']}")
    logger.info(f"MAE:   {results['MAE']:.6f} ± {results['MAE_std']:.6f}")
    logger.info(f"PSNR:  {results['PSNR']:.4f} ± {results['PSNR_std']:.4f} dB")
    logger.info(f"SSIM:  {results['SSIM']:.4f} ± {results['SSIM_std']:.4f}")
    logger.info(f"LPIPS: {results['LPIPS']:.6f} ± {results['LPIPS_std']:.6f}")
    logger.info(f"FID:   {results['FID']:.4f}")
    logger.info("=" * 50)
    
    # 保存结果到文件
    results_path = os.path.join(args.output_dir, 'evaluation_results.yaml')
    with open(results_path, 'w') as f:
        yaml.dump(results, f, default_flow_style=False)
    logger.info(f"Results saved to {results_path}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="评估模型性能")
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型权重路径 (.safetensors 或 .pth)')
    parser.add_argument('--lpips_model_path', type=str, 
                        default='data/evaluation_model/alexnet-owt-7be5be79.pth',
                        help='LPIPS 模型权重路径')
    parser.add_argument('--test_dir', type=str, 
                        default='data/raw_dataset/dataset/dataset/testset',
                        help='测试数据集目录')
    parser.add_argument('--output_dir', type=str, default='./evaluation_output',
                        help='输出目录')
    parser.add_argument('--image_size', type=int, default=128,
                        help='图像尺寸')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='批量大小')
    parser.add_argument('--time_steps', type=int, default=2000,
                        help='扩散时间步数')
    parser.add_argument('--device', type=str, default='cuda',
                        help='设备')
    parser.add_argument('--save_images', action='store_true',
                        help='是否保存生成的图像')
    
    args = parser.parse_args()
    evaluate(args)


if __name__ == '__main__':
    main()
