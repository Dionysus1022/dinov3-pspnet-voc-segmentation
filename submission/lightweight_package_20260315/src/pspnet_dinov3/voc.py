from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable


VOC12AUG_SPLIT = Path("ImageSets/Segmentation/aug.txt")
VOC12AUG_MASKS = Path("SegmentationClassAug")


def _iter_dataset_dicts(dataset_cfg: Any) -> Iterable[dict[str, Any]]:
    if not isinstance(dataset_cfg, dict):
        return

    yield dataset_cfg

    nested_dataset = dataset_cfg.get("dataset")
    if isinstance(nested_dataset, dict):
        yield from _iter_dataset_dicts(nested_dataset)

    nested_datasets = dataset_cfg.get("datasets")
    if isinstance(nested_datasets, list):
        for child in nested_datasets:
            yield from _iter_dataset_dicts(child)


def set_dataset_data_root(dataset_cfg: Any, data_root: str) -> None:
    for dataset in _iter_dataset_dicts(dataset_cfg):
        if dataset.get("type") == "ConcatDataset":
            continue
        if (
            "data_root" in dataset
            or "ann_file" in dataset
            or "data_prefix" in dataset
        ):
            dataset["data_root"] = data_root


def dataset_uses_voc12aug(dataset_cfg: Any) -> bool:
    for dataset in _iter_dataset_dicts(dataset_cfg):
        ann_file = dataset.get("ann_file")
        if isinstance(ann_file, str) and ann_file.replace("\\", "/").endswith("aug.txt"):
            return True

        data_prefix = dataset.get("data_prefix")
        if isinstance(data_prefix, dict):
            seg_map_path = data_prefix.get("seg_map_path")
            if (
                isinstance(seg_map_path, str)
                and seg_map_path.replace("\\", "/").endswith("SegmentationClassAug")
            ):
                return True

    return False


def validate_voc12aug_files(
    cfg: Any,
    data_root: str | Path,
    *,
    loader_names: Iterable[str],
) -> None:
    needs_voc12aug = any(
        loader_name in cfg
        and "dataset" in cfg[loader_name]
        and dataset_uses_voc12aug(cfg[loader_name]["dataset"])
        for loader_name in loader_names
    )
    if not needs_voc12aug:
        return

    root = Path(data_root)
    missing_paths: list[Path] = []

    aug_split = root / VOC12AUG_SPLIT
    if not aug_split.is_file():
        missing_paths.append(aug_split)

    aug_masks = root / VOC12AUG_MASKS
    if not aug_masks.is_dir():
        missing_paths.append(aug_masks)

    if missing_paths:
        formatted_paths = "\n".join(f"- {path}" for path in missing_paths)
        raise FileNotFoundError(
            "The current config uses voc12aug, but the required files are missing:\n"
            f"{formatted_paths}\n"
            "Please place aug.txt and SegmentationClassAug under data/VOCdevkit/VOC2012."
        )


def prepare_voc_data_loaders(
    cfg: Any,
    data_root: str | Path,
    *,
    loader_names: Iterable[str],
) -> str:
    resolved_root = str(Path(data_root))

    if "data_root" in cfg:
        cfg.data_root = resolved_root

    for loader_name in loader_names:
        if loader_name in cfg and "dataset" in cfg[loader_name]:
            set_dataset_data_root(cfg[loader_name]["dataset"], resolved_root)

    validate_voc12aug_files(cfg, resolved_root, loader_names=loader_names)
    return resolved_root
