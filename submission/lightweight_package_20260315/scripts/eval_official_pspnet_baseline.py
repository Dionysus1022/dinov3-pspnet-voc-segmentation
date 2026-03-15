from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "artifacts"
    / "checkpoints"
    / "pspnet_r50-d8_512x512_20k_voc12aug_20200617_101958-ed5dfbd9.pth"
)
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "pspnet_r50_voc12_baseline.py"
DEFAULT_WORK_DIR = PROJECT_ROOT / "artifacts" / "eval" / "pspnet_r50_voc12_baseline_official"
DEFAULT_EVAL_SCRIPT = PROJECT_ROOT / "scripts" / "eval_pspnet_baseline.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the official PSPNet R50 VOC12Aug checkpoint as the baseline."
    )
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
        help="Path to the official PSPNet VOC12Aug checkpoint.",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="Path to the baseline config.",
    )
    parser.add_argument(
        "--work-dir",
        default=str(DEFAULT_WORK_DIR),
        help="Directory for evaluation outputs.",
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Enable test-time augmentation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Official checkpoint not found: {checkpoint_path}\n"
            "Please download it first or pass --checkpoint explicitly."
        )

    command = [
        sys.executable,
        str(DEFAULT_EVAL_SCRIPT),
        "--config",
        str(Path(args.config)),
        "--checkpoint",
        str(checkpoint_path),
        "--work-dir",
        str(Path(args.work_dir)),
    ]
    if args.tta:
        command.append("--tta")

    subprocess.run(command, check=True, cwd=PROJECT_ROOT)


if __name__ == "__main__":
    main()
