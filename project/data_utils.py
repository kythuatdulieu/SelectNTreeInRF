"""Các tiện ích phục vụ tải và tiền xử lý tập dữ liệu."""
from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.datasets import (
    fetch_20newsgroups,
    fetch_california_housing,
    fetch_openml,
    load_breast_cancer,
    load_digits,
    load_iris,
    load_wine,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

Array = np.ndarray


class DatasetUnavailableError(RuntimeError):
    """Báo lỗi khi không thể tải các tập dữ liệu tùy chọn (ví dụ đang offline)."""


def load_dataset(
    name: str,
    *,
    test_size: float,
    random_state: int,
) -> Tuple[Array, Array, Array, Array, str]:
    """Tải tập dữ liệu theo tên và trả về các phần train/test cùng loại bài toán.

    Hàm bao bọc các loader chuẩn của scikit-learn/OpenML, đảm bảo dữ liệu được
    chia train/test theo `test_size`, tái lập bằng `random_state` và chuẩn hoá
    bằng `StandardScaler` với bài toán bảng. Nếu bộ dữ liệu có pipeline riêng
    (như adult, creditcard, văn bản), hàm sẽ chuyển tiếp sang helper tương ứng.

    Args:
        name: Định danh bộ dữ liệu (ví dụ "iris", "california", ...).
        test_size: Tỷ lệ dành cho tập kiểm tra.
        random_state: Seed để việc tách dữ liệu có thể tái lập.

    Returns:
        Bộ 5 phần tử `(X_train, X_test, y_train, y_test, task_type)` với task_type
        nhận giá trị "classification" hoặc "regression".
    """

    if name == "iris":
        dataset = load_iris()
        task_type = "classification"
        X, y = dataset.data, dataset.target
    elif name == "wine":
        dataset = load_wine()
        task_type = "classification"
        X, y = dataset.data, dataset.target
    elif name == "digits":
        dataset = load_digits()
        task_type = "classification"
        X, y = dataset.data, dataset.target
    elif name == "breast_cancer":
        dataset = load_breast_cancer()
        task_type = "classification"
        X, y = dataset.data, dataset.target
    elif name == "california":
        dataset = fetch_california_housing()
        task_type = "regression"
        X, y = dataset.data, dataset.target
    elif name == "diabetes":
        X, y = _load_diabetes_dataset(test_size=test_size, random_state=random_state)
        task_type = "regression"
    elif name == "bike_sharing":
        X, y = _load_bike_sharing(test_size=test_size, random_state=random_state)
        task_type = "regression"
    elif name == "adult":
        X_train, X_test, y_train, y_test = _load_adult_dataset(
            test_size=test_size,
            random_state=random_state,
        )
        return X_train, X_test, y_train, y_test, "classification"
    elif name == "creditcard":
        X_train, X_test, y_train, y_test = _load_creditcard_dataset(
            test_size=test_size,
            random_state=random_state,
        )
        return X_train, X_test, y_train, y_test, "classification"
    elif name == "covertype":
        X_train, X_test, y_train, y_test = _load_covertype_dataset(
            test_size=test_size,
            random_state=random_state,
        )
        return X_train, X_test, y_train, y_test, "classification"
    elif name == "20newsgroups":
        X_train, X_test, y_train, y_test = _load_20newsgroups_dataset(
            test_size=test_size,
            random_state=random_state,
        )
        return X_train, X_test, y_train, y_test, "classification"
    else:
        raise ValueError(f"Unknown dataset: {name}")

    stratify = y if task_type == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, task_type


def _load_adult_dataset(*, test_size: float, random_state: int):
    """Tiền xử lý và trả về tập Adult Income (bài toán phân loại).

    Dữ liệu gốc chứa cả cột số và hạng mục, vì vậy hàm xây dựng `ColumnTransformer`
    gồm pipeline chuẩn hoá số + one-hot hoá danh mục, đồng thời xử lý giá trị mất
    bằng `SimpleImputer`. Dữ liệu đầu ra đã sẵn sàng cho Random Forest và trả về
    bộ (X_train, X_test, y_train, y_test).
    """

    try:
        dataset = fetch_openml(name="adult", version=2, as_frame=True)
    except Exception as exc:  # pragma: no cover - phụ thuộc kết nối mạng
        raise DatasetUnavailableError(
            "Adult dataset requires internet access. Update config.DATASETS to "
            "remove 'adult' or ensure connectivity."
        ) from exc

    X = dataset.data.replace("?", np.nan)
    y = (dataset.target == ">50K").astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    return X_train_proc, X_test_proc, y_train, y_test


def _load_diabetes_dataset(*, test_size: float, random_state: int):
    """Tiền xử lý tập Pima Indians Diabetes (mang tính hồi quy).

    Hàm áp dụng pipeline tương tự adult để xử lý dữ liệu hỗn hợp, sau đó ép kiểu
    nhãn về float nhằm tương thích với metric hồi quy và trả về bộ splits.
    """
    try:
        dataset = fetch_openml(name="diabetes", version=1, as_frame=True)
    except Exception as exc:  # pragma: no cover - phụ thuộc kết nối mạng
        raise DatasetUnavailableError(
            "Diabetes dataset requires internet access."
        ) from exc

    X = dataset.data.copy()
    y = dataset.target.copy()

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )

    # Ưu tiên chuyển nhãn đích sang float; nếu không được thì mã hóa số
    if y.dtype.kind in {"O", "U"}:
        y = y.astype("category").cat.codes.astype(float)
    else:
        y = y.astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=None,
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    return X_train_proc, X_test_proc, y_train, y_test


def _load_creditcard_dataset(*, test_size: float, random_state: int):
    """Chuẩn hoá tập phát hiện gian lận thẻ tín dụng và trả về splits.

    Bộ dữ liệu đã được PCA sẵn nên chỉ cần chuẩn hoá bổ sung và stratify khi tách
    train/test để hạn chế mất cân bằng nặng.
    """
    try:
        dataset = fetch_openml(name="creditcard", version=1, as_frame=True)
    except Exception as exc:  # pragma: no cover - phụ thuộc kết nối mạng
        raise DatasetUnavailableError(
            "Credit Card Fraud dataset requires internet access."
        ) from exc

    df = dataset.data.copy()
    df["Class"] = dataset.target.astype(int)
    df = df.sample(frac=1.0, random_state=random_state)  # tráo mẫu để bớt lệch
    X = df.drop(columns=["Class"]).to_numpy()
    y = df["Class"].to_numpy()

    stratify = y
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test), y_train, y_test


def _load_covertype_dataset(*, test_size: float, random_state: int):
    """Tiền xử lý và trả về tập Covertype (phân loại nhiều lớp).

    Vì dữ liệu đã ở dạng số nên chỉ cần chuẩn hoá và stratify để giữ phân bố lớp.
    """
    try:
        dataset = fetch_openml(name="covertype", version=3, as_frame=True)
    except Exception as exc:  # pragma: no cover - phụ thuộc kết nối mạng
        raise DatasetUnavailableError(
            "Covertype dataset requires internet access."
        ) from exc

    X = dataset.data.select_dtypes(include=[np.number]).to_numpy()
    y = dataset.target.astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test), y_train, y_test


def _load_20newsgroups_dataset(*, test_size: float, random_state: int):
    """Sinh ma trận TF-IDF cho bài toán phân loại văn bản 20 Newsgroups.

    Văn bản được lọc header/footer và chuyển sang vector TF-IDF cố định 5000 đặc
    trưng để phù hợp với Random Forest vốn không xử lý chuỗi trực tiếp.
    """
    try:
        data = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
    except Exception as exc:  # pragma: no cover - phụ thuộc kết nối mạng
        raise DatasetUnavailableError(
            "20 Newsgroups dataset requires internet access."
        ) from exc

    texts = data.data
    targets = data.target

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        texts,
        targets,
        test_size=test_size,
        random_state=random_state,
        stratify=targets,
    )

    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train_text).toarray()
    X_test_vec = vectorizer.transform(X_test_text).toarray()
    return X_train_vec, X_test_vec, y_train, y_test


def _load_bike_sharing(*, test_size: float, random_state: int):
    """Tập Bike Sharing (dữ liệu theo giờ) cho bài toán hồi quy từ OpenML.

    Hàm loại bỏ các cột dư thừa (casual/registered), áp dụng tiền xử lý hỗn hợp
    số-hạng mục tương tự adult rồi trả về ma trận đặc trưng đã sẵn sàng huấn luyện.
    """
    try:
        dataset = fetch_openml(name="Bike_Sharing_Demand", version=2, as_frame=True)
    except Exception as exc:  # pragma: no cover - phụ thuộc kết nối mạng
        raise DatasetUnavailableError(
            "Bike sharing dataset requires internet access."
        ) from exc

    df = dataset.frame
    df = df.drop(columns=["casual", "registered"])
    y = df["count"].to_numpy()
    X = df.drop(columns=["count"])

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    return X_train_proc, X_test_proc, y_train, y_test
