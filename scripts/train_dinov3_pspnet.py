from __future__ import annotations

import argparse
import re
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
    if "dinov3" in config_name and "dinov3" not in work_dir_name:
        raise ValueError(
            f"Mismatched work_dir: config '{config_name}' should not write to '{work_dir_name}'."
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train DINOv3 + PSPNet on VOC and test immediately after training."
    )
    parser.add_argument(
        "--config",
        default=r"configs\dinov3_pspnet_vits16_voc12.py",
        help="Path to the training config.",
    )
    parser.add_argument(
        "--work-dir",
        default=r"artifacts\work_dirs\dinov3_pspnet_vits16_voc12",
        help="Directory for logs and checkpoints.",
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
    parser.add_argument(
        "--max-iters",
        type=int,
        default=None,
        help="Optional total training iterations override, e.g. 40000 to continue a 20k run to 40k.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest checkpoint in work_dir.",
    )
    parser.add_argument(
        "--resume-from",
        default=None,
        help="Resume from a specific checkpoint path instead of work_dir/last_checkpoint.",
    )
    return parser.parse_args()


def maybe_extend_iter_schedulers(cfg: Config, old_max_iters: int, new_max_iters: int) -> None:
    if "param_scheduler" not in cfg or new_max_iters <= old_max_iters:
        return

    schedulers = cfg.param_scheduler
    if not isinstance(schedulers, list):
        return

    for scheduler in schedulers:
        if not isinstance(scheduler, dict):
            continue
        if scheduler.get("end") == old_max_iters:
            scheduler["end"] = new_max_iters


def parse_iter_from_checkpoint(checkpoint_path: str | None) -> int | None:
    if not checkpoint_path:
        return None
    match = re.search(r"iter_(\d+)\.pth$", checkpoint_path.replace("\\", "/"))
    if match is None:
        return None
    return int(match.group(1))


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

    old_max_iters = int(cfg.train_cfg.max_iters)
    if args.max_iters is not None:
        if args.max_iters <= 0:
            raise ValueError("--max-iters must be a positive integer.")
        cfg.train_cfg.max_iters = args.max_iters
        maybe_extend_iter_schedulers(cfg, old_max_iters, args.max_iters)

    if "data_root" in cfg:
        prepare_voc_data_loaders(
            cfg,
            resolve_project_path(cfg.data_root),
            loader_names=("train_dataloader", "val_dataloader", "test_dataloader"),
        )

    if "checkpoint_file" in cfg:
        cfg.checkpoint_file = str(resolve_project_path(cfg.checkpoint_file))

    if "model" in cfg and "backbone" in cfg.model and "weights_path" in cfg.model.backbone:
        cfg.model.backbone.weights_path = str(
            resolve_project_path(cfg.model.backbone.weights_path)
        )

    resumed_from = None
    if args.resume_from:
        resumed_from = str(resolve_project_path(args.resume_from))
        cfg.resume = resumed_from
        cfg.load_from = None
    elif args.resume:
        cfg.resume = True
        cfg.load_from = None
        resumed_from = read_last_checkpoint(cfg.work_dir)

    resume_iter = parse_iter_from_checkpoint(resumed_from)
    if resume_iter is not None and int(cfg.train_cfg.max_iters) <= resume_iter:
        raise ValueError(
            f"max_iters={cfg.train_cfg.max_iters} must be greater than resumed iteration "
            f"{resume_iter}. Try --max-iters {resume_iter + 20000}."
        )

    runner = Runner.from_cfg(cfg)
    print(
        f"Starting DINOv3 + PSPNet training: work_dir={cfg.work_dir}, "
        f"max_iters={cfg.train_cfg.max_iters}, log_interval={cfg.default_hooks.logger.interval}"
    )
    print(f"Resolved config path: {config_path}")
    if resumed_from:
        print(f"Resuming from checkpoint: {resumed_from}")
    print("Training logs will show the current iteration and ETA in the format Iter(train) [x/total].")
    runner.train()
    print("Training finished. Running test immediately on the final model state...")
    metrics = runner.test()
    results_file = append_test_result(
        experiment_name="dinov3_pspnet_vits16_voc12",
        metrics=metrics,
        config_path=config_path,
        work_dir=cfg.work_dir,
        checkpoint=read_last_checkpoint(cfg.work_dir),
        stage="train_then_test",
        extra={
            "log_interval": args.log_interval,
            "val_interval": cfg.train_cfg.val_interval,
            "max_iters": cfg.train_cfg.max_iters,
            "resumed_from": resumed_from,
        },
    )
    print(f"Test results appended to: {results_file}")


if __name__ == "__main__":
    main()
