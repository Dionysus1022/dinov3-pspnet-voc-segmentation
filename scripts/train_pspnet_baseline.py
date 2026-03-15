from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pspnet_dinov3.bootstrap import ensure_project_paths, resolve_project_path
from src.pspnet_dinov3.results import append_test_result, read_last_checkpoint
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
    parser = argparse.ArgumentParser(
        description="Train the PSPNet ResNet-50 baseline on VOC and test immediately after training."
    )
    parser.add_argument(
        "--config",
        default=r"configs\pspnet_r50_voc12_baseline.py",
        help="Path to the training config.",
    )
    parser.add_argument(
        "--work-dir",
        default=r"artifacts\work_dirs\pspnet_r50_voc12_baseline",
        help="Directory for logs and checkpoints.",
    )
    parser.add_argument(
        "--backbone-checkpoint",
        default=None,
        help="Optional pretrained ResNet-50 checkpoint path.",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="How often to print training progress. Logs include current iter and ETA.",
    )
    parser.add_argument(
        "--val-interval",
        type=int,
        default=None,
        help="Optional validation interval override during training.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    register_all_modules()

    config_path = str(resolve_project_path(args.config))
    cfg = Config.fromfile(config_path)
    cfg.work_dir = str(resolve_project_path(args.work_dir))
    validate_work_dir(config_path, cfg.work_dir)

    if "default_hooks" in cfg and "logger" in cfg.default_hooks:
        cfg.default_hooks.logger.interval = args.log_interval

    if args.val_interval is not None:
        cfg.train_cfg.val_interval = args.val_interval

    if "data_root" in cfg:
        prepare_voc_data_loaders(
            cfg,
            resolve_project_path(cfg.data_root),
            loader_names=("train_dataloader", "val_dataloader", "test_dataloader"),
        )

    if args.backbone_checkpoint:
        cfg.checkpoint_file = str(resolve_project_path(args.backbone_checkpoint))

    if "checkpoint_file" in cfg and cfg.checkpoint_file:
        cfg.checkpoint_file = str(resolve_project_path(cfg.checkpoint_file))
        cfg.model.pretrained = cfg.checkpoint_file
    else:
        cfg.model.pretrained = None

    runner = Runner.from_cfg(cfg)
    print(
        f"Starting baseline training: work_dir={cfg.work_dir}, "
        f"max_iters={cfg.train_cfg.max_iters}, log_interval={cfg.default_hooks.logger.interval}"
    )
    print(f"Resolved config path: {config_path}")
    print("Training logs will show the current iteration and ETA in the format Iter(train) [x/total].")
    runner.train()
    print("Training finished. Running test immediately on the final model state...")
    metrics = runner.test()
    results_file = append_test_result(
        experiment_name="pspnet_r50_voc12_baseline",
        metrics=metrics,
        config_path=config_path,
        work_dir=cfg.work_dir,
        checkpoint=read_last_checkpoint(cfg.work_dir),
        stage="train_then_test",
        extra={
            "log_interval": args.log_interval,
            "val_interval": cfg.train_cfg.val_interval,
        },
    )
    print(f"Test results appended to: {results_file}")


if __name__ == "__main__":
    main()
