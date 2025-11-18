"""Các hàm tiện ích để định lượng độ ổn định của mô hình."""
from __future__ import annotations

from itertools import combinations
from typing import Iterable, Sequence, Set

import numpy as np

Array = np.ndarray


def prediction_std(predictions: Sequence[Array]) -> float:
    """Tính độ lệch chuẩn trung bình của dự đoán qua các lần chạy.

    Args:
        predictions: Danh sách mảng dự đoán có dạng (R, N[, C]) với R lần chạy.

    Returns:
        Một số thực biểu thị độ dao động trung bình; càng thấp càng ổn định.
    """
    if not predictions:
        raise ValueError("predictions must not be empty")

    stacked = np.stack(predictions, axis=0)

    # Nếu dự đoán là xác suất (R, N, C) thì chỉ lấy xác suất lớp dương
    if stacked.ndim == 3 and stacked.shape[-1] == 2:
        stacked = stacked[..., 1]

    # Gộp các chiều còn lại thành trục mẫu để trục 0 là số lần chạy
    flattened = stacked.reshape(stacked.shape[0], -1)
    sample_std = np.std(flattened, axis=0)
    return float(np.mean(sample_std))


def jaccard_topk(importances: Sequence[Array], k: int) -> float:
    """Tính Jaccard trung bình của nhóm top-k đặc trưng giữa các lần chạy.

    Args:
        importances: Danh sách vector tầm quan trọng thu được ở mỗi lần chạy.
        k: Số đặc trưng đứng đầu cần so sánh, tự động giới hạn theo số feature.

    Returns:
        Jaccard trung bình ∈ [0, 1], càng cao chứng tỏ top-k ổn định.
    """
    if not importances:
        raise ValueError("importances must not be empty")
    n_features = importances[0].shape[0]
    k = min(k, n_features)

    top_sets: Iterable[Set[int]] = (
        set(np.argsort(imp)[::-1][:k]) for imp in importances
    )
    top_sets = list(top_sets)

    if len(top_sets) < 2:
        return 1.0

    scores = []
    for left, right in combinations(top_sets, 2):
        union = len(left | right)
        scores.append(len(left & right) / union if union else 1.0)

    return float(np.mean(scores))
