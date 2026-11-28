import numpy as np

# Mở rộng phân tích biệt thức tuyến tính cho bài toán phân loại đa lớp (Multi-class LDA).
class MulticlassLDA:
    # Khởi tạo số chiều không gian con n_components cần chiếu.
    def __init__(self, n_components=2):
        self.n_components = n_components
        self.scalings_ = None

    # Giải bài toán trị riêng tổng quát giữa ma trận liên lớp Sb và nội lớp Sw.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Tính vector trung bình tổng thể mu và trung bình từng lớp mu_c.
        # 2. Tính ma trận phân tán nội lớp Sw = sum(S_c) và liên lớp Sb = sum(N_c * (mu_c - mu)(mu_c - mu)^T).
        # 3. Tìm các trị riêng và vector riêng của ma trận Sw^(-1) * Sb.
        # 4. Lấy n_components vector riêng ứng với trị riêng lớn nhất làm self.scalings_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Chiếu dữ liệu X vào không gian con phân biệt.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Trả về X @ self.scalings_.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")

    # Dự đoán nhãn lớp bằng khoảng cách Euclid tới tâm các lớp trong không gian đã chiếu.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Chiếu X và các tâm lớp vào không gian con.
        # 2. Gán nhãn cho mỗi mẫu theo tâm lớp gần nhất.
        # 3. Trả về mảng nhãn dự đoán.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    mc_lda = MulticlassLDA(n_components=2)
    print('MulticlassLDA initialized successfully.')
