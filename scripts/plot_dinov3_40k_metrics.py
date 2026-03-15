from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt


VAL_PATTERN = re.compile(r"aAcc:\s*([0-9.]+)\s+mIoU:\s*([0-9.]+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot DINOv3 validation mIoU and aAcc over the full 40k training run."
    )
    parser.add_argument(
        "--first-log",
        default=r"artifacts\work_dirs\dinov3_pspnet_vits16_voc12\20260314_123849\20260314_123849.log",
        help="Path to the initial 20k training log.",
    )
    parser.add_argument(
        "--second-log",
        default=r"artifacts\work_dirs\dinov3_pspnet_vits16_voc12\20260314_230024\20260314_230024.log",
        help="Path to the resumed 20k->40k training log.",
    )
    parser.add_argument(
        "--val-interval",
        type=int,
        default=2000,
        help="Validation interval used during training.",
    )
    parser.add_argument(
        "--first-start-iter",
        type=int,
        default=2000,
        help="Iteration for the first validation point in the first log.",
    )
    parser.add_argument(
        "--second-start-iter",
        type=int,
        default=22000,
        help="Iteration for the first validation point in the second log.",
    )
    parser.add_argument(
        "--output",
        default=r"artifacts\results\dinov3_40k_miou_aacc_curve.png",
        help="Path to the output PNG.",
    )
    return parser.parse_args()


def extract_metrics(log_path: Path) -> list[tuple[float, float]]:
    metrics: list[tuple[float, float]] = []
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "Iter(val) [1449/1449]" not in line:
            continue
        match = VAL_PATTERN.search(line)
        if match is None:
            continue
        aacc = float(match.group(1))
        miou = float(match.group(2))
        metrics.append((aacc, miou))
    if not metrics:
        raise ValueError(f"No validation metrics found in: {log_path}")
    return metrics


def build_iterations(start_iter: int, interval: int, count: int) -> list[int]:
    return [start_iter + interval * idx for idx in range(count)]


def main() -> None:
    args = parse_args()

    first_log = Path(args.first_log)
    second_log = Path(args.second_log)
    output_path = Path(args.output)

    first_metrics = extract_metrics(first_log)
    second_metrics = extract_metrics(second_log)

    first_iters = build_iterations(args.first_start_iter, args.val_interval, len(first_metrics))
    second_iters = build_iterations(args.second_start_iter, args.val_interval, len(second_metrics))

    iterations = first_iters + second_iters
    aacc_values = [value[0] for value in first_metrics + second_metrics]
    miou_values = [value[1] for value in first_metrics + second_metrics]

    best_idx = max(range(len(miou_values)), key=miou_values.__getitem__)
    best_iter = iterations[best_idx]
    best_miou = miou_values[best_idx]
    final_iter = iterations[-1]
    final_miou = miou_values[-1]
    final_aacc = aacc_values[-1]

    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax1 = plt.subplots(figsize=(12, 6.8))
    ax2 = ax1.twinx()

    miou_line = ax1.plot(
        iterations,
        miou_values,
        color="#1f77b4",
        marker="o",
        linewidth=2.2,
        label="mIoU",
    )
    aacc_line = ax2.plot(
        iterations,
        aacc_values,
        color="#ff7f0e",
        marker="s",
        linestyle="--",
        linewidth=2.0,
        label="aAcc",
    )

    ax1.scatter(best_iter, best_miou, color="#1f77b4", s=90, zorder=5)
    ax1.annotate(
    f"Best mIoU\niter {best_iter}: {best_miou:.2f}",
    xy=(best_iter, best_miou),
    xytext=(best_iter - 600, best_miou + 1.2),
    arrowprops=dict(arrowstyle="->", color="#1f77b4"),
    fontsize=10,
    color="#1f77b4",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="#1f77b4"),
)
    ax2.scatter(final_iter, final_aacc, color="#ff7f0e", s=80, zorder=5)
    ax2.annotate(
        f"Final aAcc\niter {final_iter}: {final_aacc:.2f}",
        xy=(final_iter, final_aacc),
        xytext=(final_iter - 7200, final_aacc - 1.0),
        arrowprops=dict(arrowstyle="->", color="#ff7f0e"),
        fontsize=10,
        color="#ff7f0e",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="#ff7f0e"),
    )

    ax1.set_title(
        "DINOv3 + PSPNet on VOC12Aug: Validation mIoU and aAcc over 40k Training",
        pad=14,
    )
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("mIoU", color="#1f77b4")
    ax2.set_ylabel("aAcc", color="#ff7f0e")
    ax1.set_xlim(min(iterations) - 1000, max(iterations) + 1000)
    ax1.set_xticks(iterations)
    ax1.tick_params(axis="x", rotation=45)
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")

    lines = miou_line + aacc_line
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="lower right")

    summary_text = (
        f"Final: iter {final_iter}, mIoU {final_miou:.2f}, aAcc {final_aacc:.2f}\n"
        f"Best mIoU: iter {best_iter}, mIoU {best_miou:.2f}"
    )
    ax1.text(
        0.015,
        0.97,
        summary_text,
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="#bbbbbb"),
    )

    fig.subplots_adjust(top=0.90, right=0.88, bottom=0.14)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved figure to: {output_path}")


if __name__ == "__main__":
    main()
