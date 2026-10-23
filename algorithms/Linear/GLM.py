import numpy as np

class GLMScratch:
    def __init__(self, link_func, inverse_link, link_derivative, learning_rate=0.01, n_iters=1000):
        # link_func: g(mu) = eta
        self.link_func = link_func
        # inverse_link: mu = g^(-1)(eta) (còn gọi là hàm kích hoạt / mean function)
        self.inverse_link = inverse_link
        # link_derivative: đạo hàm của hàm liên kết g'(mu)
        self.link_derivative = link_derivative
        
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        y = y.ravel()

        for _ in range(self.n_iters):
            # 1. Tính tuyến tính (linear predictor): eta = X*w + b
            eta = np.dot(X, self.weights) + self.bias
            
            # 2. Áp dụng hàm ngược liên kết để ra giá trị dự đoán kỳ vọng mu = g^(-1)(eta)
            mu = self.inverse_link(eta)
            
            # 3. Tính gradient thông qua quy tắc chuỗi (Chain Rule) tổng quát cho GLM
            # d_loss / d_eta = (mu - y) * g'(mu) tùy thuộc vào hàm phương sai, 
            # ở đây ta dùng dạng rút gọn phổ biến qua sai số dự đoán:
            error = mu - y
            
            dw = (1 / n_samples) * np.dot(X.T, error)
            db = (1 / n_samples) * np.sum(error)
            
            # 4. Cập nhật tham số
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict(self, X):
        eta = np.dot(X, self.weights) + self.bias
        return self.inverse_link(eta)


# --- ĐOẠN CODE KIỂM THỬ (TEST SCRIPT VỚI TRƯỜNG HỢP IDENTITY LINK - TƯƠNG ĐƯƠNG LINEAR REGRESSION) ---
if __name__ == "__main__":
    # Định nghĩa Link Identity cho trường hợp phân phối chuẩn (Gaussian GLM)
    identity_link = lambda mu: mu
    inverse_identity = lambda eta: eta
    identity_derivative = lambda mu: np.ones_like(mu)

    # 1. Sinh dữ liệu giả lập
    np.random.seed(42)
    X = np.random.rand(100, 2) * 10
    true_w = np.array([2.0, -3.0])
    true_b = 5.0
    y = np.dot(X, true_w) + true_b + np.random.randn(100) * 0.5

    # 2. Huấn luyện GLM với liên kết Identity
    model = GLMScratch(
        link_func=identity_link, 
        inverse_link=inverse_identity, 
        link_derivative=identity_derivative, 
        learning_rate=0.01, 
        n_iters=1000
    )
    model.fit(X, y)

    # 3. In kết quả
    print(f"Trọng số thực tế: w = {true_w}, b = {true_b}")
    print(f"Trọng số GLM học được: w = {model.weights}, b = {model.bias:.4f}")

    # 4. Dự đoán thử
    X_test = np.array([[1.0, 2.0], [3.0, 1.0]])
    print("Dự đoán cho X_test:", model.predict(X_test))