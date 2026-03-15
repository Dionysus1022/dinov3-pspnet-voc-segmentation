from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pspnet_dinov3.bootstrap import ensure_project_paths

ensure_project_paths()

from mmseg.apis import inference_model, init_model
from mmseg.apis import show_result_pyplot
from mmseg.utils import register_all_modules


def main():
    register_all_modules()

    config_file = PROJECT_ROOT / "third_party" / "mmsegmentation" / "configs" / "pspnet" / "pspnet_r50-d8_4xb2-40k_cityscapes-512x1024.py"
    checkpoint_file = PROJECT_ROOT / "artifacts" / "checkpoints" / "pspnet_r50-d8_512x1024_40k_cityscapes_20200605_003338-2966598c.pth"
    image_file = PROJECT_ROOT / "artifacts" / "test.jpg"
    out_file = PROJECT_ROOT / "artifacts" / "pspnet_demo_result.jpg"

    model = init_model(str(config_file), str(checkpoint_file), device="cuda:0")
    result = inference_model(model, str(image_file))
    show_result_pyplot(
        model,
        str(image_file),
        result,
        show=False,
        out_file=str(out_file),
        opacity=0.5,
    )

    print("推理完成，结果已保存到：", out_file)


if __name__ == "__main__":
    main()
