import numpy as np


# Phân tích Thành phần Chính (PCA) tìm không gian con trực giao tối đa hóa phương sai thông qua SVD ổn định số học.
class PCA:
    # Khởi tạo số thành phần chính n_components (số nguyên hoặc tỷ lệ phương sai giữ lại trong (0, 1)).
    def __init__(self, n_components=2):
        self.n_components = n_components
        self.mean_ = None
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None

    # Tâm hóa dữ liệu X_c = X - mu rồi phân rã SVD để trích xuất thành phần chính không cần lập ma trận X^T X.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Tính self.mean_ = np.mean(X, axis=0) và X_centered = X - self.mean_.
        # 2. Chạy U, S, Vt = np.linalg.svd(X_centered, full_matrices=False).
        # 3. Tính phương sai giải thích var = (S ** 2) / (N - 1) và tỷ lệ var / sum(var).
        # 4. Chọn k thành phần đầu của Vt lưu vào self.components_ (k, d).
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Chiếu dữ liệu xuống không gian k chiều: (X - mean_) @ components_.T.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Trả về (X - self.mean_) @ self.components_.T.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")

    # Tái tạo xấp xỉ dữ liệu về không gian gốc theo Định lý Eckart-Young-Mirsky.
    def inverse_transform(self, Z):
        # Hướng dẫn:
        # 1. Trả về Z @ self.components_ + self.mean_.
        raise NotImplementedError("Hãy tự cài đặt hàm inverse_transform tại đây")


# Phân rã Giá trị Kỳ dị Cắt cụt (Truncated SVD) xấp xỉ hạng thấp A_k = U_k Sigma_k V_k^T không tâm hóa dữ liệu.
class TruncatedSVD:
    # Khởi tạo hạng xấp xỉ n_components k.
    def __init__(self, n_components=2):
        self.n_components = n_components
        self.singular_values_ = None
        self.components_ = None

    # Phân rã A = U Sigma V^T (hoặc Power Iteration / Randomized SVD cho ma trận thưa lớn) và giữ top-k thành phần.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Tính U, S, Vt = np.linalg.svd(X, full_matrices=False) (KHÔNG trừ trung bình của X).
        # 2. Lưu self.singular_values_ = S[:k] và self.components_ = Vt[:k].
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Chiếu dữ liệu X lên k vector kỳ dị phải hàng đầu.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Trả về X @ self.components_.T.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")


if __name__ == "__main__":
    print(PCA(), TruncatedSVD())
