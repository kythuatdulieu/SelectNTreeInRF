"""Điểm khởi chạy thực hiện quét Random Forest trên các tập benchmark."""
from __future__ import annotations

from pprint import pprint

from config import (
    DATASETS,
    FIGURES_DIR,
    IMP_JACCARD_TOL,
    N_TREES_GRID,
    PERF_MARGIN_FRAC,
    PRED_STD_TOL,
    RANDOM_STATE_BASE,
    RESULTS_DIR,
    REPEATS,
    TEST_SIZE,
    TREES_PER_FEATURE_FACTOR,
)
from data_utils import DatasetUnavailableError, load_dataset
from plot_utils import plot_dataset_summary
from rf_experiments import run_rf_experiment
from results_io import save_results
from selection import select_optimal_t


def main() -> None:
    """Quét toàn bộ bộ dữ liệu cấu hình và ghi lại kết quả + biểu đồ tổng hợp.

    Với mỗi dataset, hàm sẽ tải dữ liệu, xây dựng lưới số cây (gồm cả điểm
    động 10 x số feature), chạy thí nghiệm Random Forest nhiều lần, áp dụng
    logic chọn T*, lưu số liệu, vẽ biểu đồ và in log phục vụ đánh giá.
    """
    for dataset_name in DATASETS:
        print(f"\n=== Dataset: {dataset_name} ===")
        try:
            X_train, X_test, y_train, y_test, task_type = load_dataset(
                dataset_name,
                test_size=TEST_SIZE,
                random_state=RANDOM_STATE_BASE,
            )
        except DatasetUnavailableError as exc:
            print(f"Skipping dataset {dataset_name}: {exc}")
            continue

        dynamic_trees = TREES_PER_FEATURE_FACTOR * X_train.shape[1]
        n_trees_grid = sorted(set(N_TREES_GRID + [dynamic_trees]))
        print(
            "Sử dụng lưới số cây:",
            n_trees_grid,
            f"(T thêm = {dynamic_trees} = {TREES_PER_FEATURE_FACTOR} x số feature)",
        )

        results = run_rf_experiment(
            X_train,
            X_test,
            y_train,
            y_test,
            task_type=task_type,
            n_trees_grid=n_trees_grid,
            repeats=REPEATS,
            random_state_base=RANDOM_STATE_BASE,
        )

        selection = select_optimal_t(
            dataset=dataset_name,
            task_type=task_type,
            results=results,
            perf_margin_frac=PERF_MARGIN_FRAC,
            pred_std_tol=PRED_STD_TOL,
            imp_jaccard_tol=IMP_JACCARD_TOL,
        )

        print(
            f"T*={selection.t_star} (metric={selection.perf_metric}, "
            f"threshold={selection.perf_threshold:.4f})"
        )
        print(
            f"Performance candidates: {selection.perf_candidates}, "
            f"Stability candidates: {selection.stability_candidates}"
        )

        figure_path = plot_dataset_summary(
            dataset=dataset_name,
            task_type=task_type,
            results=results,
            selection=selection,
            output_dir=FIGURES_DIR,
        )
        print(f"Saved summary plot to {figure_path}")

        json_path = save_results(
            dataset=dataset_name,
            task_type=task_type,
            results=results,
            selection=selection,
            output_dir=RESULTS_DIR,
        )
        print(f"Saved raw metrics to {json_path}")

        # Tùy chọn in toàn bộ chỉ số thô để tiện kiểm tra
        for n_trees, metrics in results.items():
            print(f"T={n_trees} -> ")
            pprint(metrics)


if __name__ == "__main__":
    main()
