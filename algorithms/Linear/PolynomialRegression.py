import numpy as np

class PolynomialRegressionScratch:
    def __init__(self, degree=2, learning_rate=0.01, n_iters=1000):
        self.degree = degree
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def _transform(self, X):
        # Biến đổi X thành các cột đa thức từ bậc 1 đến degree
        # X có thể là mảng 2 chiều (n_samples, n_features)
        poly_features = [X]
        for d in range(2, self.degree + 1):
            poly_features.append(X ** d)
        return np.hstack(poly_features)

    def fit(self, X, y):
        # 1. Chuyển đổi không gian đặc trưng sang dạng đa thức
        X_poly = self._transform(X)
        n_samples, n_features = X_poly.shape
        
        # 2. Khởi tạo trọng số và bias
        self.weights = np.zeros(n_features)
        self.bias = 0
        y = y.ravel()

        # 3. Vòng lặp Gradient Descent
        for _ in range(self.n_iters):
            # Tính giá trị dự đoán
            y_predicted = np.dot(X_poly, self.weights) + self.bias
            
            # Tính đạo hàm
            dw = (1 / n_samples) * np.dot(X_poly.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)
            
            # Cập nhật tham số
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict(self, X):
        # 1. Biến đổi dữ liệu mới sang dạng đa thức
        X_poly = self._transform(X)
        # 2. Trả về kết quả dự đoán
        return np.dot(X_poly, self.weights) + self.bias


# --- ĐOẠN CODE KIỂM THỬ (TEST SCRIPT) ---
if __name__ == "__main__":
    # Sinh dữ liệu phi tuyến tính bậc 2: y = 2*x^2 - 3*x + 5 + noise
    np.random.seed(42)
    X = np.random.rand(100, 1) * 5 - 2  # Giá trị từ -2 đến 3
    y = 2 * (X.ravel() ** 2) - 3 * X.ravel() + 5 + np.random.randn(100) * 0.5

    # Huấn luyện mô hình với degree = 2
    model = PolynomialRegressionScratch(degree=2, learning_rate=0.01, n_iters=5000)
    model.fit(X, y)

    print(f"Trọng số học được (Weights): {model.weights}")
    print(f"Bias học được: {model.bias:.4f}")

    # Dự đoán thử
    X_test = np.array([[1.0], [2.0]])
    print("Dự đoán cho X_test [1.0, 2.0]:", model.predict(X_test))