import numpy as np

class BayesianRegressionScratch:
    def __init__(self, alpha=1.0, beta=1.0):
        self.alpha = alpha  # Độ chính xác tiên nghiệm của trọng số (Prior precision)
        self.beta = beta    # Độ chính xác của nhiễu (Noise precision / Likelihood precision)
        self.w_mean = None  # Kỳ vọng của vector trọng số hậu nghiệm
        self.w_cov = None   # Ma trận hiệp phương sai hậu nghiệm

    def fit(self, X, y):
        n_samples, n_features = X.shape
        
        # Thêm cột 1 vào X để tính toán luôn hệ số bias (intercept)
        X_b = np.hstack([np.ones((n_samples, 1)), X])
        n_p = X_b.shape[1]
        y = y.ravel()

        # 1. Tính ma trận hiệp phương sai hậu nghiệm (Posterior Covariance: S_N)
        # S_N^(-1) = alpha * I + beta * X^T * X
        S_inv = self.alpha * np.eye(n_p) + self.beta * np.dot(X_b.T, X_b)
        self.w_cov = np.linalg.inv(S_inv)

        # 2. Tính kỳ vọng của vector trọng số hậu nghiệm (Posterior Mean: w_mean)
        # w_mean = beta * S_N * X^T * y
        self.w_mean = self.beta * np.dot(self.w_cov, np.dot(X_b.T, y))

    def predict(self, X):
        n_samples = X.shape[0]
        # Thêm cột 1 vào X_test để khớp với bias đã học
        X_b = np.hstack([np.ones((n_samples, 1)), X])
        
        # Dự đoán giá trị trung bình (Predictive Mean)
        y_pred = np.dot(X_b, self.w_mean)
        return y_pred


# --- ĐOẠN CODE KIỂM THỬ (TEST SCRIPT) ---
if __name__ == "__main__":
    # 1. Sinh dữ liệu giả lập
    np.random.seed(42)
    X = np.random.rand(100, 2) * 10
    true_w = np.array([2.5, -1.5])
    true_b = 4.0
    y = np.dot(X, true_w) + true_b + np.random.randn(100) * 0.5

    # 2. Huấn luyện mô hình Bayesian Regression
    model = BayesianRegressionScratch(alpha=0.1, beta=2.0)
    model.fit(X, y)

    # 3. In kết quả trọng số học được (w_mean[0] là bias, các phần tử sau là trọng số các đặc trưng)
    print(f"Trọng số thực tế (True weights): w = {true_w}, b = {true_b}")
    print(f"Trọng số trung bình Bayesian học được: b = {model.w_mean[0]:.4f}, w = {model.w_mean[1:]}")

    # 4. Dự đoán thử nghiệm
    X_test = np.array([[1.0, 2.0], [3.0, 1.0]])
    print("Dự đoán cho X_test:", model.predict(X_test))