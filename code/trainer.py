import torch
import copy
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from safetensors.torch import save_file
import os
from transformers import get_cosine_schedule_with_warmup
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.utils.tensorboard import SummaryWriter
from accelerate.logging import get_logger


class EMA():
    def __init__(self, beta=0.9999):
        super().__init__()
        self.beta = beta
    
    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)
    
    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new
    

class Trainer:
    def __init__(self, diffusion, training_args, train_dataset, test_dataset, compute_metrics=None):
        self.training_args = training_args  # 保存 training_args 引用
        self.num_train_epochs = training_args.num_train_epochs
        self.learning_rate = training_args.learning_rate
        self.eval_steps = training_args.eval_steps

        # 初始化 Accelerator
        self.accelerator = Accelerator(
            mixed_precision=training_args.mixed_precision,
            gradient_accumulation_steps=training_args.gradient_accumulation_steps
        )
        set_seed(training_args.seed)

        self.logger = get_logger(__name__)
        
        self.device = self.accelerator.device
        self.diffusion = diffusion
        self.model = diffusion.denoise_fn

        train_sampler = torch.utils.data.RandomSampler(train_dataset)
        self.train_dataloader = DataLoader(
            train_dataset, sampler=train_sampler, batch_size=training_args.per_device_train_batch_size,
            num_workers=4, pin_memory=True
        )
        test_sampler = torch.utils.data.RandomSampler(test_dataset)
        self.test_dataloader = DataLoader(
            test_dataset, sampler=test_sampler, batch_size=training_args.per_device_eval_batch_size,
            num_workers=4, pin_memory=True
        )
        self.compute_metrics_fn = compute_metrics

        # 创建输出目录
        os.makedirs(training_args.output_dir, exist_ok=True)

        # 优化器
        self.optimizer = AdamW(diffusion.parameters(), lr=training_args.learning_rate, betas=(0.9, 0.999), eps=1e-8)

        # 学习率调度器（使用实际优化步数）
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=training_args.warmup_steps,
            num_training_steps=self.num_train_epochs * len(self.train_dataloader)
        )

        # 使用 Accelerator 包装模型、优化器、数据加载器
        self.diffusion, self.optimizer, self.train_dataloader, self.test_dataloader, self.scheduler = \
            self.accelerator.prepare(
                self.diffusion, self.optimizer, self.train_dataloader, self.test_dataloader, self.scheduler
            )

        # 在 accelerator.prepare 之后设置噪声调度，确保 buffer 在正确的设备上
        self.accelerator.unwrap_model(self.diffusion).set_new_noise_schedule(self.device)

        # 初始化EMA模型 (在 accelerator.prepare 之后)
        self.ema_model = copy.deepcopy(self.accelerator.unwrap_model(self.diffusion))
        self.ema_updater = EMA(beta=training_args.ema_decay)

        if self.accelerator.is_main_process:
            self.writer = SummaryWriter(log_dir=os.path.join(training_args.output_dir, 'runs'))
        
        self.global_step = 0

    def train(self):
        # 计算实际的优化步数（考虑梯度累积）
        num_update_steps_per_epoch = len(self.train_dataloader) // self.training_args.gradient_accumulation_steps
        total_steps = self.num_train_epochs * num_update_steps_per_epoch
        
        training_pbar = tqdm(
            total=total_steps, 
            desc="Training", 
            disable=not self.accelerator.is_main_process
        )
        
        for epoch in range(self.num_train_epochs):
            self.diffusion.train()
            
            for batch_idx, batch in enumerate(self.train_dataloader):
                with self.accelerator.accumulate(self.diffusion):
                    y_cond = batch['y_cond']   # 侵蚀后的图像
                    y_0 = batch['y_0']          # 真实目标图像
                    mask = batch['mask']        # 掩码
                    noise = batch['noise']      # 噪声
                    
                    self.optimizer.zero_grad()
                    
                    # 前向传播计算损失
                    loss = self.diffusion(y_0=y_0, y_cond=y_cond, mask=mask, noise=noise)
                    
                    # 反向传播 (使用 accelerator)
                    self.accelerator.backward(loss)
                    
                    # 梯度裁剪
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(self.diffusion.parameters(), max_norm=1.0)
                    
                    self.optimizer.step()
                    self.scheduler.step()
                
                # 只在梯度同步时（即真正完成一次优化步骤后）更新计数和记录
                if self.accelerator.sync_gradients:
                    # 更新EMA模型 (使用未包装的模型)
                    if self.accelerator.is_main_process:
                        self.ema_updater.update_model_average(self.ema_model, self.accelerator.unwrap_model(self.diffusion))
                    
                    self.global_step += 1
                    
                    # 更新进度条显示
                    training_pbar.update(1)
                    
                    # 打印日志 (只在主进程)
                    if self.global_step % self.training_args.logging_steps == 0:
                        current_lr = self.optimizer.param_groups[0]['lr']
                        if self.accelerator.is_main_process:
                            self.writer.add_scalar('train/batch_loss', loss.item(), self.global_step)
                            self.writer.add_scalar('train/learning_rate', current_lr, self.global_step)
                            self.logger.info(f"Epoch [{epoch+1}/{self.num_train_epochs}], Step [{self.global_step}], Loss: {loss.item():.4f}, LR: {current_lr:.6f}")

                
                    # 保存checkpoint (只在主进程)
                    if self.global_step % self.training_args.save_steps == 0:
                        self._save_checkpoint()

                    if self.global_step % self.eval_steps == 0:
                        self.evaluate()
        
        self.evaluate()
        training_pbar.close()
        # 保存最终模型
        self._save_checkpoint()

    def evaluate(self):
        self.diffusion.eval()

        avg_scores = {
            # "MAE": 0.0,
            # "PSNR": 0.0,
            # "SSIM": 0.0,
            # "LPIPS": 0.0,
            # "FID": 0.0,
            "loss": 0.0
        }
        count = 0

        test_pbar = tqdm(
            total=len(self.test_dataloader), 
            desc="Evaluating", 
            disable=not self.accelerator.is_main_process
        )
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.test_dataloader):
                y_cond_batch = batch['y_cond']   # 侵蚀后的图像
                y_0_batch = batch['y_0']          # 真实目标图像
                mask_batch = batch['mask']        # 掩码
                noise_batch = batch['noise']            # 噪声

                loss = self.diffusion(y_0=y_0_batch, y_cond=y_cond_batch, mask=mask_batch, noise=noise_batch)
                avg_scores['loss'] += loss.item()

                # y_t, _ = self.diffusion.restoration(y_cond_batch, mask=mask_batch)
                # scores = self.compute_metrics_fn(y_t, y_0_batch)
                # for k, v in scores.items():
                #     avg_scores[k] += v
                count += 1
                test_pbar.update(1)
        test_pbar.close()

        avg_scores = {k: v / len(self.test_dataloader) for k, v in avg_scores.items()}

        if self.accelerator.is_main_process:
            for k, v in avg_scores.items():
                self.writer.add_scalar(f'eval/{k}', v, self.global_step)
            self.logger.info(f"Evaluation at Step {self.global_step}: " + ", ".join([f"{k}: {v:.4f}" for k, v in avg_scores.items()]))

        self.diffusion.train()

    def _save_checkpoint(self):
        """保存checkpoint（使用accelerator.save_model）"""
        self.accelerator.wait_for_everyone()
        
        checkpoint_dir = os.path.join(self.training_args.output_dir, f'checkpoint_{self.global_step+1}')
        
        # 使用 accelerator.save_model 保存扩散模型
        self.accelerator.save_model(
            self.diffusion, 
            checkpoint_dir,
            safe_serialization=True
        )
        
        # 保存EMA模型 (只在主进程)
        if self.accelerator.is_main_process:
            ema_path = os.path.join(checkpoint_dir, 'ema_model.safetensors')
            save_file(self.ema_model.state_dict(), ema_path)
