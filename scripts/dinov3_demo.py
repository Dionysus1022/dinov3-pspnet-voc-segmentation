from __future__ import annotations

import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import v2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pspnet_dinov3.bootstrap import ensure_project_paths

ensure_project_paths()


def make_transform(img_size: int = 224):
    return v2.Compose([
        v2.ToImage(),
        v2.Resize((img_size, img_size), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])


def main():
    repo_dir = PROJECT_ROOT / "third_party" / "dinov3"
    weight_path = PROJECT_ROOT / "artifacts" / "checkpoints" / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
    image_path = PROJECT_ROOT / "artifacts" / "test.jpg"

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    print("project_root:", PROJECT_ROOT)
    print("repo_dir exists:", repo_dir.exists())
    print("weight exists:", weight_path.exists())
    print("image exists:", image_path.exists())

    from dinov3.hub.backbones import dinov3_vits16

    model = dinov3_vits16(weights=str(weight_path))
    model = model.to(device)
    model.eval()

    image = Image.open(image_path).convert("RGB")
    x = make_transform(224)(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        y = model(x)

    print("output type:", type(y))
    if isinstance(y, torch.Tensor):
        print("output shape:", y.shape)
        print("dtype:", y.dtype)
        print("device:", y.device)
    else:
        print("output:", y)


if __name__ == "__main__":
    main()
