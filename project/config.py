"""Các hằng số cấu hình dùng chung cho toàn bộ thí nghiệm."""

# Danh sách bộ dữ liệu lõi để phân tích trade-off perf – ổn định – chi phí
DATASETS = [
    # Phân loại nhỏ-vừa: vẫn đủ feature để đo stability
    "wine",
    "digits",
    "breast_cancer",
    # Tabular trung bình & lớn: nhấn mạnh chi phí và sự hội tụ
    # "adult",       # cần tải từ OpenML; bỏ qua nếu không có mạng
    # "creditcard",  # case mất cân bằng mạnh, dùng để bàn thêm về metric
    # "covertype",   # tốn thời gian hơn nhưng cực kỳ hữu ích cho cost curve
]

# Có thể giữ các bộ dưới đây cho mục đích minh hoạ hoặc case đặc biệt
# IRIS_DATASET = "iris"
# NEWSGROUP_DATASET = "20newsgroups"

# Lưới số cây cần quét; thêm các giá trị cao hơn cho dữ liệu lớn
# N_TREES_GRID = [10, 50, 100, 200, 500, 1000]
N_TREES_GRID = list(range(25, 1025, 25))

# Số lần khởi tạo ngẫu nhiên cho mỗi giá trị T
REPEATS = 10

# Seed chung để mọi mô-đun giữ được tính tái lập
RANDOM_STATE_BASE = 42

# Tỷ lệ dành cho tập kiểm tra
TEST_SIZE = 0.3

# Tạo thêm một số cây động: hệ số nhân với số lượng feature của dataset
TREES_PER_FEATURE_FACTOR = 10

# ---- Các tham số cho bước chọn T* và vẽ biểu đồ ----

# Yêu cầu T được chọn phải giữ được hiệu suất trung bình trong khoảng này
# chỉ chấp nhận số cây nếu điểm trung bình của nó không kém điểm tốt nhất quá 0,5%.
PERF_MARGIN_FRAC = 0.005  # 0.5%

# Cho phép std dự đoán của T tối đa bằng (1 + tol) * giá trị nhỏ nhất quan sát được
# loại số cây có độ dao động dự đoán lớn hơn 105% mức dao động nhỏ nhất đã thấy.
PRED_STD_TOL = 0.05

# Cho phép chỉ số Jaccard tầm quan trọng giảm xuống (1 - tol) * giá trị lớn nhất quan sát được
# loại số cây có mức trùng khớp tầm quan trọng đặc trưng thấp hơn 95% mức cao nhất đã thấy.
IMP_JACCARD_TOL = 0.05

# Thư mục mặc định lưu hình
FIGURES_DIR = "figures"

# Thư mục lưu các chỉ số dạng JSON theo từng bộ dữ liệu
RESULTS_DIR = "results"
