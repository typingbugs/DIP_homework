from torchvision import transforms
from PIL import Image
import torch
from torchvision.utils import save_image
from pathlib import Path
from tqdm import tqdm


def synthesis_image(image_path, mask_path, output_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    img = Image.open(image_path).convert('RGB')
    mask = Image.open(mask_path).convert('RGB')

    img = transform(img)
    mask = transform(mask)

    image = torch.mul(img, mask)

    save_image(image, output_path)


def main(image_dir, mask_dir, output_dir):
    image_dir = Path(image_dir)
    mask_dir = Path(mask_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    file_list = [f.name for f in image_dir.iterdir() if f.is_file()]
    for filename in tqdm(file_list, desc="Synthesizing images"):
        image_path = image_dir / filename
        mask_path = mask_dir / filename.replace('real', 'mask')
        output_path = output_dir / filename.replace('real', 'eroded')
        synthesis_image(image_path, mask_path, output_path)


if __name__ == '__main__':
    image_dir = "data/real"
    mask_dir = "data/mask"
    output_dir = "data/eroded"
    main(image_dir, mask_dir, output_dir)