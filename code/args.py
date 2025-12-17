from dataclasses import dataclass, field
import yaml
import argparse
from transformers import HfArgumentParser

@dataclass
class ModelArguments:
    time_steps: int = field(default=2000, metadata={"help": "扩散时间步数"})


@dataclass
class DataArguments:
    image_size: int = field(default=128, metadata={"help": "图像尺寸"})
    input_dir: str = field(default='../data/raw_dataset/dataset/trainset', metadata={"help": "训练数据目录"})
    lpips_model_path: str = field(default='data/evaluation_model/alexnet-owt-7be5be79.pth', metadata={"help": "LPIPS模型路径"})


@dataclass
class TrainingArguments:
    seed: int = field(default=42, metadata={"help": "随机种子"})
    output_dir: str = field(default='./output', metadata={"help": "输出目录"})
    num_train_epochs: int = field(default=100, metadata={"help": "训练轮数"})
    per_device_train_batch_size: int = field(default=4, metadata={"help": "批大小"})
    per_device_eval_batch_size: int = field(default=4, metadata={"help": "评估批大小"})
    learning_rate: float = field(default=1e-4, metadata={"help": "学习率"})
    device: str = field(default='cuda:0', metadata={"help": "训练设备"})
    save_steps: int = field(default=10, metadata={"help": "模型保存频率（每多少个epoch保存一次）"})
    logging_steps: int = field(default=100, metadata={"help": "日志打印频率（每多少个batch打印一次）"})
    ema_decay: float = field(default=0.9999, metadata={"help": "EMA衰减率"})
    warmup_steps: int = field(default=500, metadata={"help": "学习率预热步数"})
    eval_steps: int = field(default=1, metadata={"help": "评估频率（每多少个epoch评估一次）"})
    mixed_precision: str = field(default='no', metadata={"help": "混合精度训练: 'no', 'fp16', 'bf16'"})
    gradient_accumulation_steps: int = field(default=1, metadata={"help": "梯度累积步数"})


def get_args():
    parser = argparse.ArgumentParser(description="训练参数")
    parser.add_argument('--config', type=str, default=None, help='配置文件路径（YAML格式）')

    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_dict(config)

    return model_args, data_args, training_args