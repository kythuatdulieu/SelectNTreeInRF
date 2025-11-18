"""Logic lựa chọn số cây tối ưu T*."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Mapping, Tuple
Metrics = Mapping[str, float]
ResultsDict = Mapping[int, Metrics]


@dataclass
class SelectionResult:
    dataset: str
    task_type: str
    t_star: int
    perf_metric: str
    perf_threshold: float
    perf_best_t: int
    perf_best_value: float
    perf_candidates: List[int]
    stability_candidates: List[int]
    pred_std_threshold: float
    imp_jaccard_threshold: float


def _perf_keys(task_type: str) -> Tuple[str, str, bool]:
    """Trả về bộ (mean_key, std_key, cờ higher_is_better).

    Classification dùng accuracy, regression dùng R² (cùng chuẩn là càng cao
    càng tốt), các metric khác có thể mở rộng sau.
    """
    if task_type == "classification":
        return "acc_mean", "acc_std", True
    if task_type == "regression":
        return "r2_mean", "r2_std", True
    raise ValueError(f"Unsupported task type: {task_type}")


def _find_best(
    values: Mapping[int, float],
    *,
    higher_is_better: bool,
) -> Tuple[int, float]:
    """Tìm (T, giá trị) tốt nhất tuỳ vào việc metric tối ưu hoá lên hay xuống."""
    if higher_is_better:
        return max(values.items(), key=lambda kv: kv[1])
    return min(values.items(), key=lambda kv: kv[1])


def select_optimal_t(
    *,
    dataset: str,
    task_type: str,
    results: ResultsDict,
    perf_margin_frac: float,
    pred_std_tol: float,
    imp_jaccard_tol: float,
) -> SelectionResult:
    """Chọn T nhỏ nhất vẫn duy trì hiệu suất cao và ổn định.

    Thuật toán ba bước: (1) giữ các T nằm trong biên hiệu suất dựa trên ngưỡng
    tương đối + 1-SE, (2) lọc theo độ ổn định dự đoán/độ trùng top-k, (3) chọn T
    nhỏ nhất còn lại, hoặc fallback hợp lý khi không giao nhau.
    """

    mean_key, std_key, higher_is_better = _perf_keys(task_type)
    perf_values = {t: metrics[mean_key] for t, metrics in results.items() if metrics.get(mean_key) is not None}
    if not perf_values:
        raise ValueError(f"Performance metric {mean_key} missing from results")

    perf_best_t, perf_best_val = _find_best(perf_values, higher_is_better=higher_is_better)
    best_std = results[perf_best_t].get(std_key, 0.0) or 0.0

    if higher_is_better:
        rel_threshold = perf_best_val * (1 - perf_margin_frac)
        se_threshold = perf_best_val - best_std
        perf_threshold = max(rel_threshold, se_threshold)
        perf_candidates = [
            t
            for t, value in perf_values.items()
            if value >= perf_threshold - 1e-12
        ]
    else:
        rel_threshold = perf_best_val * (1 + perf_margin_frac)
        se_threshold = perf_best_val + best_std
        perf_threshold = min(rel_threshold, se_threshold)
        perf_candidates = [
            t
            for t, value in perf_values.items()
            if value <= perf_threshold + 1e-12
        ]

    perf_candidates.sort()

    pred_std_vals = {t: metrics["pred_std"] for t, metrics in results.items()}
    min_pred_std = min(pred_std_vals.values())
    pred_threshold = min_pred_std * (1 + pred_std_tol)
    pred_candidates = [t for t, val in pred_std_vals.items() if val <= pred_threshold + 1e-12]

    imp_vals = {t: metrics["imp_jaccard"] for t, metrics in results.items()}
    max_imp = max(imp_vals.values())
    imp_threshold = max_imp * (1 - imp_jaccard_tol)
    imp_candidates = [t for t, val in imp_vals.items() if val >= imp_threshold - 1e-12]

    stability_candidates = sorted(set(pred_candidates) & set(imp_candidates))

    combined_candidates = sorted(set(perf_candidates) & set(stability_candidates))

    if combined_candidates:
        t_star = combined_candidates[0]
    elif perf_candidates:
        # quay về T đạt ngưỡng hiệu suất nhưng có độ ổn định tốt nhất
        t_star = min(
            perf_candidates,
            key=lambda t: (pred_std_vals[t], -imp_vals[t]),
        )
    else:
        t_star = perf_best_t

    return SelectionResult(
        dataset=dataset,
        task_type=task_type,
        t_star=t_star,
        perf_metric=mean_key,
        perf_threshold=perf_threshold,
        perf_best_t=perf_best_t,
        perf_best_value=perf_best_val,
        perf_candidates=perf_candidates,
        stability_candidates=stability_candidates,
        pred_std_threshold=pred_threshold,
        imp_jaccard_threshold=imp_threshold,
    )
