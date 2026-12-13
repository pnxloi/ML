import numpy as np


# Phân tích Biệt thức Tuyến tính (LDA) cho cả giảm chiều Fisher (S_W, S_B) và phân loại sinh Bayes.
class LinearDiscriminantAnalysis:
    # Khởi tạo số chiều chiếu n_components (tối đa K - 1) và hệ số co cụm shrinkage tránh S_W suy biến.
    def __init__(self, n_components=None, shrinkage=1e-4):
        self.n_components = n_components
        self.shrinkage = shrinkage
        self.classes_ = None
        self.priors_ = None
        self.means_ = None
        self.cov_inv_ = None
        self.scalings_ = None

    # Tính ma trận phân tán nội lớp S_W, liên lớp S_B và giải bài toán trị riêng tổng quát Fisher.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Tính kỳ vọng tổng thể mu, kỳ vọng từng lớp mu_c và xác suất tiên nghiệm pi_c.
        # 2. Tính S_W = sum_c sum_{x in c} (x - mu_c)(x - mu_c)^T và S_B = sum_c N_c (mu_c - mu)(mu_c - mu)^T.
        # 3. Điều chuẩn ma trận hiệp phương sai chung Sigma = S_W / (N - K) + shrinkage * I.
        # 4. Tìm các trục chiếu Fisher (eigenvectors hàng đầu của Sigma^{-1} S_B) và lưu vào self.scalings_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Chiếu dữ liệu X xuống không gian phân biệt tối đa K - 1 chiều.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Trả về X @ self.scalings_.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")

    # Phân loại bằng hàm biệt thức tuyến tính Bayes: x^T Sigma^{-1} mu_c - 0.5 mu_c^T Sigma^{-1} mu_c + log(pi_c).
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính điểm biệt thức delta_c(x) cho từng lớp c.
        # 2. Trả về self.classes_[np.argmax(scores, axis=1)].
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


# Phân tích Biệt thức Bậc hai (QDA) cho phép mỗi lớp có ma trận hiệp phương sai Sigma_c riêng.
class QuadraticDiscriminantAnalysis:
    # Khởi tạo tham số điều chuẩn ma trận hiệp phương sai reg_param.
    def __init__(self, reg_param=1e-4):
        self.reg_param = reg_param
        self.classes_ = None
        self.priors_ = None
        self.means_ = None
        self.covariances_ = None

    # Ước lượng kỳ vọng, hiệp phương sai riêng (có điều chuẩn) và tiên nghiệm cho từng lớp.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Với mỗi lớp c, tính pi_c, mu_c và Sigma_c = cov(X_c) + reg_param * I.
        # 2. Lưu các ước lượng (hoặc phân rã Cholesky / logdet của Sigma_c) để dự đoán ổn định.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán nhãn lớp dựa trên hàm biệt thức bậc hai có thêm số hạng -0.5 * log|Sigma_c|.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Với mỗi lớp c, tính -0.5 * log|Sigma_c| - 0.5 * (x - mu_c)^T Sigma_c^{-1} (x - mu_c) + log(pi_c).
        # 2. Trả về lớp có điểm cực đại.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    print(LinearDiscriminantAnalysis(), QuadraticDiscriminantAnalysis())
