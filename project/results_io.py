"""Tiện ích để lưu trữ lại các kết quả thí nghiệm thô."""
from __future__ import annotations

import json
import os
from typing import Mapping

from selection import SelectionResult

Metrics = Mapping[str, float]
ResultsDict = Mapping[int, Metrics]


def save_results(
    *,
    dataset: str,
    task_type: str,
    results: ResultsDict,
    selection: SelectionResult,
    output_dir: str,
) -> str:
    """Ghi toàn bộ metric và kết quả lựa chọn T* ra tệp JSON theo dataset."""

    os.makedirs(output_dir, exist_ok=True)
    payload = {
        "dataset": dataset,
        "task_type": task_type,
        "t_star": selection.t_star,
        "perf_metric": selection.perf_metric,
        "perf_threshold": selection.perf_threshold,
        "perf_best_t": selection.perf_best_t,
        "perf_best_value": selection.perf_best_value,
        "perf_candidates": selection.perf_candidates,
        "stability_candidates": selection.stability_candidates,
        "pred_std_threshold": selection.pred_std_threshold,
        "imp_jaccard_threshold": selection.imp_jaccard_threshold,
        "grid_results": {str(t): metrics for t, metrics in results.items()},
    }
    output_path = os.path.join(output_dir, f"{dataset}_results.json")
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    return output_path
