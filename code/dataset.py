from datasets import Dataset
from PIL import Image
from torchvision import transforms
from pathlib import Path


def build_hf_dataset(data_root):
    data_root = Path(data_root)
    eroded_dir = data_root / "eroded"
    real_dir = data_root / "real"
    noise_dir = data_root / "mask"

    eroded_files = eroded_dir.glob('eroded_*.jpg')
        
    data = []
    for idx, eroded_path in enumerate(eroded_files):
        filename = eroded_path.name
        real_path = real_dir / filename.replace('eroded', 'real')
        mask_path = noise_dir / filename.replace('eroded', 'mask')
        if real_path.exists() and mask_path.exists():
            data.append({
                "idx": idx,
                "eroded_path": str(eroded_path),
                "real_path": str(real_path),
                "mask_path": str(mask_path),
            })

    print(f"Found {len(data)} samples in dataset at {data_root}")
    return Dataset.from_list(data)
    

def hf_transform(batch, image_size):
    transform_fn = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])  # 归一化到[-1, 1]（灰度图单通道）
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
    }
    

def init_dataset(data_args, seed):
    raw_dataset = build_hf_dataset(data_args.input_dir)
    splited_datasets = raw_dataset.train_test_split(test_size=0.01, seed=seed)
    train_dataset, eval_dataset = splited_datasets['train'], splited_datasets['test']

    train_dataset.set_transform(lambda batch: hf_transform(batch, data_args.image_size))
    eval_dataset.set_transform(lambda batch: hf_transform(batch, data_args.image_size))

    return train_dataset, eval_dataset