import numpy as np

class LassoRegressionScratch:
    def __init__(self, alpha=1.0, learning_rate=0.01, n_iters=1000):
        self.alpha = alpha          # Hệ số phạt L1 (regularization strength)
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

        # Vòng lặp Gradient Descent
        for _ in range(self.n_iters):
            # 1. Tính giá trị dự đoán
            y_predicted = np.dot(X, self.weights) + self.bias
            
            # 2. Tính đạo hàm (Thêm thành phần phạt L1: alpha * sign(w), KHÔNG phạt bias)
            # Lưu ý: Đạo hàm của hàm giá trị tuyệt đối |w| là sign(w)
            dw = (1 / n_samples) * (np.dot(X.T, (y_predicted - y)) + self.alpha * np.sign(self.weights))
            db = (1 / n_samples) * np.sum(y_predicted - y)
            
            # 3. Cập nhật tham số
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict(self, X):
        # Tính toán kết quả dự đoán trên dữ liệu mới
        return np.dot(X, self.weights) + self.bias


# --- ĐOẠN CODE KIỂM THỬ (TEST SCRIPT) ---
if __name__ == "__main__":
    # 1. Sinh dữ liệu giả lập (đặc trưng thứ 2 có trọng số bằng 0 để kiểm tra tính triệt tiêu hệ số của Lasso)
    np.random.seed(42)
    X = np.random.rand(100, 3) * 10
    true_w = np.array([1.5, 0.0, 3.5])
    true_b = 5.0
    y = np.dot(X, true_w) + true_b + np.random.randn(100) * 0.5

    # 2. Huấn luyện mô hình Lasso Regression
    model = LassoRegressionScratch(alpha=0.1, learning_rate=0.01, n_iters=1000)
    model.fit(X, y)

    # 3. In kết quả so sánh
    print(f"Trọng số thực tế (True weights): w = {true_w}, b = {true_b}")
    print(f"Trọng số Lasso học được: w = {model.weights}, b = {model.bias:.4f}")

    # 4. Dự đoán thử nghiệm
    X_test = np.array([[1.0, 2.0, 3.0], [0.5, 1.5, 2.5]])
    print("Dự đoán cho X_test:", model.predict(X_test))