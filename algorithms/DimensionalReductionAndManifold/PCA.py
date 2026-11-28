import numpy as np

# Phân tích thành phần chính (Principal Component Analysis) cực đại hóa phương sai giữ lại.
class PCA:
    # Khởi tạo số lượng thành phần chính n_components cần giữ lại.
    def __init__(self, n_components=2):
        self.n_components = n_components
        self.components_ = None
        self.mean_ = None
        self.explained_variance_ = None

    # Tính toán các vector riêng của ma trận hiệp phương sai tương ứng với các trị riêng lớn nhất.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Trừ giá trị trung bình từng cột: X_centered = X - mean(X, axis=0).
        # 2. Tính ma trận hiệp phương sai C = (1 / (n - 1)) * X_centered.T @ X_centered.
        # 3. Tính các trị riêng và vector riêng của C.
        # 4. Sắp xếp giảm dần theo trị riêng và chọn n_components vector riêng đầu tiên làm components_.
        # 5. Lưu tỷ lệ phương sai giải thích.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Chiếu dữ liệu X lên không gian các thành phần chính.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Trừ self.mean_.
        # 2. Tính hình chiếu: X_proj = (X - self.mean_) @ self.components_.T.
        # 3. Trả về X_proj.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")

    # Thực hiện fit sau đó chiếu dữ liệu X.
    def fit_transform(self, X):
        # Hướng dẫn:
        # 1. Gọi self.fit(X).
        # 2. Trả về self.transform(X).
        raise NotImplementedError("Hãy tự cài đặt hàm fit_transform tại đây")


if __name__ == "__main__":
    pca = PCA(n_components=2)
    print('PCA initialized successfully.')
