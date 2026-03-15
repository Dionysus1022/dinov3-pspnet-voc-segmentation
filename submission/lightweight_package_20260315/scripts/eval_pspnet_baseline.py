from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pspnet_dinov3.bootstrap import ensure_project_paths, resolve_project_path
from src.pspnet_dinov3.results import append_test_result
from src.pspnet_dinov3.voc import prepare_voc_data_loaders

ensure_project_paths()

from mmengine.config import Config
from mmengine.runner import Runner
from mmseg.utils import register_all_modules


def validate_work_dir(config_path: str, work_dir: str) -> None:
    config_name = Path(config_path).stem.lower()
    work_dir_name = Path(work_dir).name.lower()
    if "baseline" in config_name and "baseline" not in work_dir_name:
        raise ValueError(
            f"Mismatched work_dir: config '{config_name}' should not write to '{work_dir_name}'."
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the PSPNet ResNet-50 baseline on VOC.")
    parser.add_argument(
        "--config",
        default=r"configs\pspnet_r50_voc12_baseline.py",
        help="Path to the evaluation config.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Checkpoint produced by baseline training.",
    )
    parser.add_argument(
        "--work-dir",
        default=r"artifacts\eval\pspnet_r50_voc12_baseline",
        help="Directory for evaluation artifacts.",
    )
    parser.add_argument(
        "--backbone-checkpoint",
        default=None,
        help="Optional pretrained ResNet-50 checkpoint path used by the config.",
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Enable test-time augmentation.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    register_all_modules()

    config_path = str(resolve_project_path(args.config))
    checkpoint_path = str(resolve_project_path(args.checkpoint))
    cfg = Config.fromfile(config_path)
    cfg.work_dir = str(resolve_project_path(args.work_dir))
    validate_work_dir(config_path, cfg.work_dir)
    cfg.load_from = checkpoint_path

    if "data_root" in cfg:
        prepare_voc_data_loaders(
            cfg,
            resolve_project_path(cfg.data_root),
            loader_names=("val_dataloader", "test_dataloader"),
        )

    if args.backbone_checkpoint:
        cfg.checkpoint_file = str(resolve_project_path(args.backbone_checkpoint))

    if "checkpoint_file" in cfg and cfg.checkpoint_file:
        cfg.checkpoint_file = str(resolve_project_path(cfg.checkpoint_file))
        cfg.model.pretrained = cfg.checkpoint_file
    else:
        cfg.model.pretrained = None

    if args.tta:
        cfg.test_dataloader.dataset.pipeline = cfg.tta_pipeline
        cfg.tta_model.module = cfg.model
        cfg.model = cfg.tta_model

    runner = Runner.from_cfg(cfg)
    metrics = runner.test()
    results_file = append_test_result(
        experiment_name="pspnet_r50_voc12_baseline",
        metrics=metrics,
        config_path=config_path,
        work_dir=cfg.work_dir,
        checkpoint=checkpoint_path,
        stage="eval_only",
        extra={
            "tta": args.tta,
        },
    )
    print(f"Test results appended to: {results_file}")


if __name__ == "__main__":
    main()
