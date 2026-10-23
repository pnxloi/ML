import numpy as np

class GammaRegressionScratch:
    def __init__(self, learning_rate=0.001, n_iters=1000):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        
        # Khởi tạo trọng số và bias
        self.weights = np.zeros(n_features)
        self.bias = 0
        y = y.ravel()
        
        # Đảm bảo y > 0 để tránh lỗi log hoặc chia cho 0
        y = np.maximum(y, 1e-8)

        # Vòng lặp Gradient Descent
        for _ in range(self.n_iters):
            # 1. Tính giá trị tuyến tính: eta = X*w + b
            eta = np.dot(X, self.weights) + self.bias
            
            # 2. Áp dụng hàm ngược liên kết (Exponential): mu = exp(eta)
            mu = np.exp(np.clip(eta, -500, 500))
            
            # 3. Tính đạo hàm (Gradient của Deviance/Loss đối với Gamma Regression với log-link)
            # Công thức đạo hàm: dw = (1 / m) * X^T * (1 - y / mu)
            error = 1.0 - (y / mu)
            dw = (1 / n_samples) * np.dot(X.T, error)
            db = (1 / n_samples) * np.sum(error)
            
            # 4. Cập nhật tham số
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict(self, X):
        # Dự đoán giá trị kỳ vọng (mu) cho dữ liệu mới
        eta = np.dot(X, self.weights) + self.bias
        return np.exp(np.clip(eta, -500, 500))


# --- ĐOẠN CODE KIỂM THỬ (TEST SCRIPT) ---
if __name__ == "__main__":
    # 1. Sinh dữ liệu giả lập tuân theo phân phối Gamma
    np.random.seed(42)
    X = np.random.rand(100, 2) * 2
    true_w = np.array([0.3, -0.2])
    true_b = 2.0
    
    # Tính giá trị kỳ vọng thực tế và sinh dữ liệu theo phân phối Gamma (shape=2.0)
    true_mu = np.exp(np.dot(X, true_w) + true_b)
    shape_param = 2.0
    scale_param = true_mu / shape_param
    y = np.random.gamma(shape_param, scale_param)

    # 2. Huấn luyện mô hình Gamma Regression
    model = GammaRegressionScratch(learning_rate=0.01, n_iters=2000)
    model.fit(X, y)

    # 3. In kết quả
    print(f"Trọng số thực tế: w = {true_w}, b = {true_b}")
    print(f"Trọng số Gamma học được: w = {model.weights}, b = {model.bias:.4f}")

    # 4. Dự đoán thử nghiệm
    X_test = np.array([[0.5, 1.0], [1.0, 0.5]])
    print("Dự đoán kỳ vọng cho X_test:", model.predict(X_test))