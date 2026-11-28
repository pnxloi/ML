import numpy as np

# Thuật toán Isolation Forest phát hiện bất thường bằng cách cô lập ngẫu nhiên các điểm ngoại lệ.
class IsolationForest:
    # Khởi tạo số cây cô lập, kích thước mẫu tối đa trên mỗi cây và tỷ lệ ngoại lệ dự kiến.
    def __init__(self, n_estimators=100, max_samples=256, contamination=0.1):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.trees = []

    # Xây dựng tập hợp các cây cô lập ngẫu nhiên (Isolation Trees).
    def fit(self, X):
        # Hướng dẫn:
        # 1. Lấy mẫu con max_samples từ X.
        # 2. Với mỗi cây, đệ quy phân chia dữ liệu bằng cách chọn ngẫu nhiên 1 đặc trưng và 1 giá trị cắt ngẫu nhiên trong dải [min, max].
        # 3. Dừng khi độ sâu đạt ngưỡng giới hạn log2(max_samples) hoặc mỗi nút chỉ còn 1 điểm.
        # 4. Thêm cây vào self.trees.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Tính điểm bất thường Anomaly Score dựa trên độ dài đường đi trung bình E(h(x)).
    def score_samples(self, X):
        # Hướng dẫn:
        # 1. Với mỗi điểm trong X, tính độ dài đường đi h(x) trên từng cây.
        # 2. Tính trung bình E(h(x)) và chuẩn hóa theo hàm chiều dài trung bình lý thuyết c(n).
        # 3. Trả về điểm bất thường s(x, n) = 2^(-E(h(x)) / c(n)).
        raise NotImplementedError("Hãy tự cài đặt hàm score_samples tại đây")

    # Phân loại mẫu: trả về 1 (bình thường) hoặc -1 (ngoại lệ) theo ngưỡng contamination.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính điểm bất thường cho toàn bộ mẫu.
        # 2. Xác định ngưỡng phân vị tương ứng với contamination.
        # 3. Trả về mảng nhãn 1 và -1.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    ifo = IsolationForest(n_estimators=10)
    print('IsolationForest initialized successfully.')
