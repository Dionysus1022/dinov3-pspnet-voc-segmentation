from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    python_exe = sys.executable

    dinov3_script = PROJECT_ROOT / "scripts" / "train_dinov3_pspnet.py"
    baseline_script = PROJECT_ROOT / "scripts" / "train_pspnet_baseline.py"

    subprocess.run([python_exe, str(dinov3_script)], check=True, cwd=PROJECT_ROOT)
    subprocess.run([python_exe, str(baseline_script)], check=True, cwd=PROJECT_ROOT)


if __name__ == "__main__":
    main()
