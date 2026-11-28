import numpy as np

# Phân rã giá trị suy biến SVD (A = U * Sigma * V^T) và xấp xỉ hạng thấp ma trận.
class SingularValueDecomposition:
    # Khởi tạo số giá trị suy biến hàng đầu cần giữ lại.
    def __init__(self, n_components=2):
        self.n_components = n_components
        self.U_ = None
        self.S_ = None
        self.Vt_ = None

    # Thực hiện phân rã SVD và chiếu ma trận sang không gian hạng thấp.
    def fit_transform(self, X):
        # Hướng dẫn:
        # 1. Tính ma trận hiệp phương sai X.T @ X và X @ X.T.
        # 2. Tìm các vector riêng trực giao để xác định ma trận U và V.
        # 3. Tính các giá trị suy biến s_i = sqrt(lambda_i).
        # 4. Giữ lại n_components giá trị lớn nhất.
        # 5. Trả về hình chiếu U[:, :n_components] * S[:n_components].
        raise NotImplementedError("Hãy tự cài đặt hàm fit_transform tại đây")

    # Tái tạo lại ma trận gần đúng từ các thành phần hạng thấp đã chọn.
    def reconstruct(self):
        # Hướng dẫn:
        # 1. Tính tích U @ diag(S) @ Vt.
        # 2. Trả về ma trận xấp xỉ X_approx.
        raise NotImplementedError("Hãy tự cài đặt hàm reconstruct tại đây")


if __name__ == "__main__":
    svd = SingularValueDecomposition(n_components=2)
    print('SingularValueDecomposition initialized successfully.')
