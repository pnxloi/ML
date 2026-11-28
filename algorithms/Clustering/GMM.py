import numpy as np

# Mô hình hỗn hợp Gauss (Gaussian Mixture Model) phân cụm mềm bằng thuật toán EM.
class GaussianMixtureModel:
    # Khởi tạo số thành phần Gauss n_components, số vòng lặp tối đa và ngưỡng hội tụ log-likelihood.
    def __init__(self, n_components=3, max_iters=100, tol=1e-3):
        self.n_components = n_components
        self.max_iters = max_iters
        self.tol = tol
        self.weights = None
        self.means = None
        self.covs = None

    # Tối ưu hóa tham số pi, mu, sigma bằng thuật toán Expectation-Maximization.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Khởi tạo ngẫu nhiên weights, means (bằng K-Means), và covs (ma trận đơn vị).
        # 2. Vòng lặp EM:
        #    a. E-step: Tính ma trận trách nhiệm gamma_ik = P(c_k | x_i) bằng Gaussian PDF và weights.
        #    b. M-step: Cập nhật weights, means, covs dựa trên ma trận trách nhiệm gamma.
        #    c. Tính log-likelihood tổng thể và kiểm tra điều kiện dừng khi mức tăng < tol.
        # 3. Lưu trữ các tham số đã tối ưu.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Tính xác suất hậu nghiệm thuộc về từng thành phần Gauss cho mỗi điểm.
    def predict_proba(self, X):
        # Hướng dẫn:
        # 1. Đánh giá mật độ xác suất của từng mẫu trên k phân phối Gauss.
        # 2. Nhân với trọng số weights và chuẩn hóa theo hàng.
        # 3. Trả về ma trận xác suất (n_samples x n_components).
        raise NotImplementedError("Hãy tự cài đặt hàm predict_proba tại đây")

    # Gán nhãn cụm có xác suất hậu nghiệm lớn nhất.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Lấy argmax từ predict_proba(X).
        # 2. Trả về mảng nhãn cụm.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    gmm = GaussianMixtureModel(n_components=2)
    print('GaussianMixtureModel initialized successfully.')
