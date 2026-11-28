import numpy as np

# Phân tích biệt thức tuyến tính Fischer (LDA) cho bài toán phân loại 2 lớp.
class LinearDiscriminantAnalysis:
    # Khởi tạo số chiều chiếu n_components.
    def __init__(self, n_components=1):
        self.n_components = n_components
        self.w_ = None

    # Tính toán ma trận phân tán nội lớp (Sw) và liên lớp (Sb) để tìm vector chiếu w tối ưu.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Tính vector trung bình mu_0 và mu_1 cho 2 lớp.
        # 2. Tính ma trận phân tán nội lớp: Sw = S1 + S2.
        # 3. Tính vector chiếu tối ưu w = Sw^(-1) * (mu_0 - mu_1).
        # 4. Chuẩn hóa vector w và lưu vào self.w_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Chiếu dữ liệu X lên trục phân biệt tuyến tính w.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Trả về phép nhân ma trận X @ self.w_.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")

    # Dự đoán nhãn bằng cách so sánh hình chiếu với ngưỡng phân cách trung gian.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Chiếu X lên w: X_proj = self.transform(X).
        # 2. So sánh với ngưỡng threshold = 0.5 * (mu_0_proj + mu_1_proj).
        # 3. Trả về mảng nhãn 0 hoặc 1.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    lda = LinearDiscriminantAnalysis()
    print('LinearDiscriminantAnalysis initialized successfully.')
