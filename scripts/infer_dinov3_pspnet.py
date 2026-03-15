from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pspnet_dinov3.bootstrap import ensure_project_paths, resolve_project_path
from src.pspnet_dinov3.voc import prepare_voc_data_loaders

ensure_project_paths()

from mmengine.config import Config
from mmseg.apis import inference_model, init_model, show_result_pyplot
from mmseg.utils import register_all_modules


def parse_args():
    parser = argparse.ArgumentParser(description="Run image inference with DINOv3 + PSPNet.")
    parser.add_argument(
        "--config",
        default=r"configs\dinov3_pspnet_vits16_voc12.py",
        help="Path to the inference config.",
    )
    parser.add_argument("--checkpoint", required=True, help="Trained checkpoint.")
    parser.add_argument("--image", required=True, help="Input image path.")
    parser.add_argument(
        "--out-file",
        default=r"artifacts\dinov3_pspnet_prediction.jpg",
        help="Output visualization path.",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Inference device, for example cuda:0 or cpu.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    register_all_modules()

    checkpoint_path = str(resolve_project_path(args.checkpoint))
    image_path = str(resolve_project_path(args.image))
    out_file_path = str(resolve_project_path(args.out_file))
    cfg = Config.fromfile(str(resolve_project_path(args.config)))

    if "data_root" in cfg:
        prepare_voc_data_loaders(
            cfg,
            resolve_project_path(cfg.data_root),
            loader_names=("test_dataloader",),
        )

    if "checkpoint_file" in cfg:
        cfg.checkpoint_file = str(resolve_project_path(cfg.checkpoint_file))

    if "model" in cfg and "backbone" in cfg.model and "weights_path" in cfg.model.backbone:
        cfg.model.backbone.weights_path = str(
            resolve_project_path(cfg.model.backbone.weights_path)
        )

    model = init_model(cfg, checkpoint_path, device=args.device)
    result = inference_model(model, image_path)
    show_result_pyplot(
        model,
        image_path,
        result,
        show=False,
        out_file=out_file_path,
        opacity=0.5,
    )
    print(f"Prediction saved to: {out_file_path}")


if __name__ == "__main__":
    main()
