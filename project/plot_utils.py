"""Các hàm hỗ trợ vẽ biểu đồ tóm tắt kết quả quét RF."""
from __future__ import annotations

import os
from typing import Mapping

import matplotlib

matplotlib.use("Agg")  # đảm bảo có thể vẽ khi chạy headless hoặc ngoài main thread
import matplotlib.pyplot as plt

from selection import SelectionResult

Metrics = Mapping[str, float]
ResultsDict = Mapping[int, Metrics]


def _extract_sequence(results: ResultsDict, key: str):
    """Trả về chuỗi giá trị đã sắp xếp theo số cây cho một khoá metric."""

    return [results[t][key] for t in sorted(results)]


def plot_dataset_summary(
    *,
    dataset: str,
    task_type: str,
    results: ResultsDict,
    selection: SelectionResult,
    output_dir: str,
) -> str:
    """Vẽ 3 biểu đồ (hiệu suất, ổn định, chi phí) và trả về đường dẫn tệp.

    Biểu đồ dùng để kiểm tra quy luật hội tụ khi tăng số cây, đồng thời hiển thị
    các ngưỡng đã dùng trong bước chọn T*.
    """

    os.makedirs(output_dir, exist_ok=True)
    ts = sorted(results)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4), constrained_layout=True)

    # --- Hiệu suất ---
    perf_vals = _extract_sequence(results, selection.perf_metric)
    std_key = selection.perf_metric.replace("mean", "std")
    perf_err = _extract_sequence(results, std_key)
    axes[0].errorbar(ts, perf_vals, yerr=perf_err, marker="o", capsize=4)
    axes[0].axvline(selection.t_star, color="tab:red", linestyle="--", label="T*")
    axes[0].axhline(selection.perf_threshold, color="tab:gray", linestyle=":", label="perf threshold")
    axes[0].set_xlabel("Number of trees")
    axes[0].set_ylabel(selection.perf_metric)
    axes[0].set_title("Performance vs. trees")
    axes[0].legend()

    # --- Độ ổn định ---
    pred_vals = _extract_sequence(results, "pred_std")
    imp_vals = _extract_sequence(results, "imp_jaccard")
    ax_stab = axes[1]
    ax_stab.plot(ts, pred_vals, marker="o", color="tab:blue", label="pred std (↓)")
    ax_stab.axhline(selection.pred_std_threshold, color="tab:blue", linestyle=":")
    ax_stab.set_ylabel("Prediction std")
    ax_stab.set_xlabel("Number of trees")
    ax_stab.set_title("Stability vs. trees")

    ax_imp = ax_stab.twinx()
    ax_imp.plot(ts, imp_vals, marker="s", color="tab:green", label="importance Jaccard (↑)")
    ax_imp.axhline(selection.imp_jaccard_threshold, color="tab:green", linestyle=":")
    ax_imp.set_ylabel("Importance Jaccard")

    # Gộp legend của hai trục
    lines, labels = ax_stab.get_legend_handles_labels()
    lines2, labels2 = ax_imp.get_legend_handles_labels()
    ax_stab.legend(lines + lines2, labels + labels2, loc="best")

    # --- Chi phí huấn luyện ---
    axes[2].plot(ts, _extract_sequence(results, "train_time_mean"), marker="o")
    axes[2].set_xlabel("Number of trees")
    axes[2].set_ylabel("Train time (s)")
    axes[2].set_title("Training cost")

    fig.suptitle(f"{dataset} ({task_type})")

    output_path = os.path.join(output_dir, f"{dataset}_summary.png")
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path
