import numpy as np

class ElasticNetScratch:
    def __init__(self, alpha=1.0, l1_ratio=0.5, learning_rate=0.01, n_iters=1000):
        self.alpha = alpha          # Tổng cường độ điều chuẩn (regularization strength)
        self.l1_ratio = l1_ratio    # Tỷ lệ kết hợp giữa L1 và L2 (từ 0 đến 1)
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
            
            # 2. Tính đạo hàm các thành phần phạt kết hợp L1 và L2 (KHÔNG phạt bias)
            l1_penalty = self.alpha * self.l1_ratio * np.sign(self.weights)
            l2_penalty = self.alpha * (1 - self.l1_ratio) * self.weights
            
            dw = (1 / n_samples) * (np.dot(X.T, (y_predicted - y)) + l1_penalty + l2_penalty)
            db = (1 / n_samples) * np.sum(y_predicted - y)
            
            # 3. Cập nhật tham số
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict(self, X):
        # Tính toán kết quả dự đoán trên dữ liệu mới
        return np.dot(X, self.weights) + self.bias


# --- ĐOẠN CODE KIỂM THỬ (TEST SCRIPT) ---
if __name__ == "__main__":
    # 1. Sinh dữ liệu giả lập
    np.random.seed(42)
    X = np.random.rand(100, 3) * 10
    true_w = np.array([1.5, -2.0, 3.5])
    true_b = 5.0
    y = np.dot(X, true_w) + true_b + np.random.randn(100) * 0.5

    # 2. Huấn luyện mô hình Elastic Net
    model = ElasticNetScratch(alpha=0.1, l1_ratio=0.5, learning_rate=0.01, n_iters=1000)
    model.fit(X, y)

    # 3. In kết quả so sánh
    print(f"Trọng số thực tế (True weights): w = {true_w}, b = {true_b}")
    print(f"Trọng số Elastic Net học được: w = {model.weights}, b = {model.bias:.4f}")

    # 4. Dự đoán thử nghiệm
    X_test = np.array([[1.0, 2.0, 3.0], [0.5, 1.5, 2.5]])
    print("Dự đoán cho X_test:", model.predict(X_test))