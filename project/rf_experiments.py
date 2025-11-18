"""Vòng lặp thí nghiệm Random Forest cho từng tập dữ liệu."""
from __future__ import annotations

import time
from typing import Dict, Iterable, List, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from stability import jaccard_topk, prediction_std

Array = np.ndarray


# Đặt tên alias để dễ đọc kết quả
ExperimentResults = Dict[int, Dict[str, float]]


def _mean(values: Sequence[float]) -> float:
    """Trả về trung bình dưới dạng float thuần cho danh sách giá trị."""

    return float(np.mean(values))


def _std(values: Sequence[float]) -> float:
    """Trả về độ lệch chuẩn (population) dưới dạng float thuần."""

    return float(np.std(values))


def run_rf_experiment(
    X_train: Array,
    X_test: Array,
    y_train: Array,
    y_test: Array,
    *,
    task_type: str,
    n_trees_grid: Iterable[int],
    repeats: int,
    random_state_base: int,
) -> ExperimentResults:
    """Huấn luyện và đánh giá RF trên nhiều số lượng cây khác nhau.

    Args:
        X_train/X_test/y_train/y_test: Ma trận đặc trưng và nhãn đã chuẩn hoá.
        task_type: "classification" hoặc "regression" để quyết định metric.
        n_trees_grid: Danh sách số cây cần thử.
        repeats: Số lần lặp lại mỗi cấu hình để đo độ ổn định.
        random_state_base: Seed nền dùng để tạo random_state cho từng lần lặp.

    Returns:
        Từ điển ánh xạ mỗi T sang các thống kê trung bình (acc/mse/r2, OOB,
        thời gian train, độ dao động dự đoán, Jaccard tầm quan trọng, ...).
    """

    results: ExperimentResults = {}

    for n_trees in n_trees_grid:
        perf_records: List[Dict[str, float]] = []
        oob_scores: List[float] = []
        predictions: List[Array] = []
        importances: List[Array] = []
        train_times: List[float] = []

        for idx in range(repeats):
            rs = random_state_base + idx
            if task_type == "classification":
                model = RandomForestClassifier(
                    n_estimators=n_trees,
                    oob_score=True,
                    n_jobs=-1,
                    random_state=rs,
                )
            else:
                model = RandomForestRegressor(
                    n_estimators=n_trees,
                    oob_score=True,
                    n_jobs=-1,
                    random_state=rs,
                )

            start = time.time()
            model.fit(X_train, y_train)
            train_times.append(time.time() - start)

            oob_scores.append(model.oob_score_)
            importances.append(model.feature_importances_)

            if task_type == "classification":
                y_pred = model.predict(X_test)
                y_prob = model.predict_proba(X_test)
                record = {
                    "accuracy": accuracy_score(y_test, y_pred),
                }
                if y_prob.shape[1] == 2:
                    record["auc"] = roc_auc_score(y_test, y_prob[:, 1])
                predictions.append(y_prob)
            else:
                y_pred = model.predict(X_test)
                record = {
                    "mse": mean_squared_error(y_test, y_pred),
                    "r2": r2_score(y_test, y_pred),
                }
                predictions.append(y_pred)

            perf_records.append(record)

        summary = {
            "oob_mean": _mean(oob_scores),
            "oob_std": _std(oob_scores),
            "train_time_mean": _mean(train_times),
            "pred_std": prediction_std(predictions),
            "imp_jaccard": jaccard_topk(importances, k=min(10, X_train.shape[1])),
        }

        if task_type == "classification":
            accs = [rec["accuracy"] for rec in perf_records]
            summary.update(
                {
                    "acc_mean": _mean(accs),
                    "acc_std": _std(accs),
                }
            )
            aucs = [rec.get("auc") for rec in perf_records if "auc" in rec]
            if aucs:
                summary.update(
                    {
                        "auc_mean": _mean(aucs),
                        "auc_std": _std(aucs),
                    }
                )
        else:
            mses = [rec["mse"] for rec in perf_records]
            r2s = [rec["r2"] for rec in perf_records]
            summary.update(
                {
                    "mse_mean": _mean(mses),
                    "mse_std": _std(mses),
                    "r2_mean": _mean(r2s),
                    "r2_std": _std(r2s),
                }
            )

        results[n_trees] = summary

    return results
