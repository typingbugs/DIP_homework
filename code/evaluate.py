import torch
import numpy as np
from torch.utils.data import DataLoader
from datasets import Dataset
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


# ==================== 模型加载 ====================

def load_model(checkpoint_path, model_args, device):
    """加载训练好的模型"""
    logger.info(f"Loading model from {checkpoint_path}")
    diffusion = init_model(model_args, device=device)
    diffusion.set_new_noise_schedule(device)
    state_dict = load_file(checkpoint_path)
    diffusion.load_state_dict(state_dict)
    diffusion.to(device)  # 确保模型在正确的设备上
    diffusion.eval()
    return diffusion


# ==================== 数据集构建 ====================

def build_inference_dataset(data_root, max_samples=16):
    """构建用于推理的数据集（eroded + real）"""
    data_root = Path(data_root)
    eroded_dir = data_root / "eroded"
    real_dir = data_root / "real"

    # 支持多种命名格式
    eroded_files = list(eroded_dir.glob('*.jpg')) + list(eroded_dir.glob('*.png'))
        
    data = []
    for idx, eroded_path in enumerate(sorted(eroded_files)):
        filename = eroded_path.name
        # 尝试匹配 real 文件
        real_path = real_dir / filename.replace('eroded', 'real').replace('test', 'test')
        if not real_path.exists():
            real_path = real_dir / filename  # 相同文件名
        
        if real_path.exists():
            data.append({
                "idx": idx,
                "eroded_path": str(eroded_path),
                "real_path": str(real_path),
                "filename": filename,
            })

    logger.info(f"Found {len(data)} samples in dataset at {data_root}")
    return Dataset.from_list(data[:max_samples])


def build_eval_dataset(output_dir):
    """构建用于评估的数据集（从保存的图片读取）"""
    output_dir = Path(output_dir)
    pred_dir = output_dir / "predictions"
    gt_dir = output_dir / "ground_truth"
    
    pred_files = list(pred_dir.glob('*.png'))
    
    data = []
    for idx, pred_path in enumerate(sorted(pred_files)):
        filename = pred_path.name
        gt_path = gt_dir / filename
        
        if gt_path.exists():
            data.append({
                "idx": idx,
                "pred_path": str(pred_path),
                "gt_path": str(gt_path),
                "filename": filename,
            })
    
    logger.info(f"Found {len(data)} samples for evaluation in {output_dir}")
    return Dataset.from_list(data)


def inference_transform(batch, image_size):
    """推理阶段的数据变换"""
    transform_fn = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    mask_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor()                  # [0,1]，不 normalize
    ])

    eroded = [transform_fn(Image.open(str(p)).convert("L")) for p in batch["eroded_path"]]
    real = [transform_fn(Image.open(str(p)).convert("L")) for p in batch["real_path"]]
    raw_mask = [mask_tf(Image.open(str(p)).convert("L")) for p in batch["eroded_path"]]
    mask = [(e < 0.5).float() for e in raw_mask]  # 掩码：1表示要修复的侵蚀区域，0表示已知区域

    return {
        "y_cond": eroded,
        "y_0": real,
        "mask": mask,
        "filename": batch["filename"],
    }


def eval_transform(batch, image_size):
    """评估阶段的数据变换（归一化到 [-1, 1]）"""
    transform_fn = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    pred = [transform_fn(Image.open(str(p)).convert("L")) for p in batch["pred_path"]]
    gt = [transform_fn(Image.open(str(p)).convert("L")) for p in batch["gt_path"]]

    return {
        "pred": pred,
        "gt": gt,
        "filename": batch["filename"],
    }


# ==================== 图片保存 ====================

def save_images(pred_images, gt_images, save_dir, filenames):
    """保存生成的图像"""
    pred_dir = os.path.join(save_dir, 'predictions')
    gt_dir = os.path.join(save_dir, 'ground_truth')
    
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)
    
    for i, filename in enumerate(filenames):
        # 从 [-1, 1] 转换到 [0, 255]
        pred_np = ((pred_images[i].squeeze().cpu().numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
        gt_np = ((gt_images[i].squeeze().cpu().numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
        
        base_name = os.path.splitext(filename)[0]
        Image.fromarray(pred_np, mode='L').save(os.path.join(pred_dir, f'{base_name}.png'))
        Image.fromarray(gt_np, mode='L').save(os.path.join(gt_dir, f'{base_name}.png'))


# ==================== 推理阶段 ====================

def inference(args):
    """推理阶段：运行模型并保存预测图片"""
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # 加载模型
    model_args = ModelArguments(time_steps=args.time_steps)
    diffusion = load_model(args.checkpoint, model_args, device)
    
    # 创建数据集
    test_dataset = build_inference_dataset(args.test_dir, max_samples=args.max_samples)

    test_dataset.set_transform(lambda batch: inference_transform(batch, args.image_size))
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    logger.info("Starting inference...")
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Inference"):
            y_cond = batch['y_cond'].to(device)
            y_0 = batch['y_0'].to(device)
            mask = batch['mask'].to(device)
            filenames = batch['filename']
            
            # 使用 diffusion model 生成修复图像
            restored, _ = diffusion.restoration(
                y_cond=y_cond,
                y_0=y_cond,
                mask=mask
            )
            
            # 保存图片
            save_images(restored, y_0, args.output_dir, filenames)
    
    logger.info(f"Inference completed. Results saved to {args.output_dir}")


# ==================== 评估阶段 ====================

def evaluate(args):
    """评估阶段：读取保存的图片并计算指标"""
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # 构建评估数据集（从保存的图片读取）
    eval_dataset = build_eval_dataset(args.output_dir)
    eval_dataset.set_transform(lambda batch: eval_transform(batch, args.image_size))
    
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # 初始化评估器
    logger.info("Initializing MetricsComputer...")
    metrics_computer = MetricsComputer(
        lpips_model_path=args.lpips_model_path,
        device=device
    )
    
    # 收集所有预测和目标
    all_predictions = []
    all_targets = []
    
    logger.info("Loading images for evaluation...")
    
    for batch in tqdm(eval_loader, desc="Loading"):
        pred = batch['pred']
        gt = batch['gt']
        
        all_predictions.append(pred)
        all_targets.append(gt)
    
    # 合并所有 batch
    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    logger.info(f"Total samples: {len(all_predictions)}")
    
    # 使用 MetricsComputer 的 __call__ 方法计算所有指标
    logger.info("Computing metrics...")
    scores = metrics_computer(all_predictions, all_targets)
    
    # 汇总结果
    results = {
        'MAE': float(scores['MAE']),
        'PSNR': float(scores['PSNR']),
        'SSIM': float(scores['SSIM']),
        'LPIPS': float(scores['LPIPS']),
        'FID': float(scores['FID']),
        'num_samples': len(all_predictions),
    }
    
    # 打印结果
    logger.info("=" * 50)
    logger.info("Evaluation Results:")
    logger.info("=" * 50)
    logger.info(f"Number of samples: {results['num_samples']}")
    logger.info(f"MAE:   {results['MAE']:.6f}")
    logger.info(f"PSNR:  {results['PSNR']:.4f} dB")
    logger.info(f"SSIM:  {results['SSIM']:.4f}")
    logger.info(f"LPIPS: {results['LPIPS']:.6f}")
    logger.info(f"FID:   {results['FID']:.4f}")
    logger.info("=" * 50)
    
    # 保存结果到文件
    results_path = os.path.join(args.output_dir, 'evaluation_results.yaml')
    with open(results_path, 'w') as f:
        yaml.dump(results, f, default_flow_style=False)
    logger.info(f"Results saved to {results_path}")
    
    return results


# ==================== 主函数 ====================

def main():
    args = get_args()
    
    # 推理阶段
    inference(args)
    
    # 评估阶段
    evaluate(args)
    
    
def get_args():
    parser = argparse.ArgumentParser(description="模型推理与评估")
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='模型权重路径 (.safetensors)')
    parser.add_argument('--time_steps', type=int, default=2000,
                        help='扩散时间步数')
    parser.add_argument('--test_dir', type=str, 
                        default='data/raw_dataset/dataset/dataset/testset',
                        help='测试数据集目录')
    parser.add_argument('--max_samples', type=int, default=16,
                        help='最大测试样本数')
    parser.add_argument('--output_dir', type=str, default='data/evaluation_output',
                        help='输出目录')
    parser.add_argument('--image_size', type=int, default=128,
                        help='图像尺寸')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='批量大小')
    
    parser.add_argument('--lpips_model_path', type=str, 
                        default='data/evaluation_model/alexnet-owt-7be5be79.pth',
                        help='LPIPS 模型权重路径')
    
    # 设备
    parser.add_argument('--device', type=str, default='cuda',
                        help='设备')
    
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    main()
