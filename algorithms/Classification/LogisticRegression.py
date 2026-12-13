import numpy as np


# Mô hình Hồi quy Logistic cho phân loại nhị phân (Sigmoid) và đa lớp (Softmax) có điều chuẩn L2.
class LogisticRegression:
    # Khởi tạo tốc độ học, số vòng lặp, hệ số điều chuẩn L2 (C hoặc l2_reg) và ngưỡng hội tụ.
    def __init__(self, lr=0.01, max_iters=1000, l2_reg=0.0, tol=1e-6):
        self.lr = lr
        self.max_iters = max_iters
        self.l2_reg = l2_reg
        self.tol = tol
        self.weights_ = None
        self.bias_ = None
        self.classes_ = None

    # Hàm Sigmoid ổn định số học tránh tràn exp() với logit âm lớn.
    def _sigmoid(self, z):
        # Hướng dẫn:
        # 1. Chia nhánh z >= 0: 1 / (1 + exp(-z)) và z < 0: exp(z) / (1 + exp(z)) (hoặc dùng np.clip).
        raise NotImplementedError("Hãy tự cài đặt hàm _sigmoid tại đây")

    # Hàm Softmax ổn định số học bằng kỹ thuật trừ max theo hàng (log-sum-exp shift).
    def _softmax(self, Z):
        # Hướng dẫn:
        # 1. Dịch Z_shift = Z - np.max(Z, axis=1, keepdims=True).
        # 2. Tính exp_Z = np.exp(Z_shift) và trả về exp_Z / np.sum(exp_Z, axis=1, keepdims=True).
        raise NotImplementedError("Hãy tự cài đặt hàm _softmax tại đây")

    # Tối ưu hóa Negative Log-Likelihood (Cross-Entropy) + phạt L2 bằng Gradient Descent.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Xác định số lớp K = len(np.unique(y)) và lưu self.classes_.
        # 2. Nếu K == 2: dùng Sigmoid và Binary Cross-Entropy; nếu K > 2: one-hot hóa y và dùng Softmax.
        # 3. Tính gradient dw = (1/N) * X^T (p - y) + l2_reg * w (KHÔNG phạt bias), db = mean(p - y).
        # 4. Cập nhật tham số cho tới khi hội tụ hoặc đạt self.max_iters.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán phân phối xác suất hậu nghiệm P(y = c | x).
    def predict_proba(self, X):
        # Hướng dẫn:
        # 1. Tính logit Z = X @ self.weights_ + self.bias_.
        # 2. Áp dụng _sigmoid (nhị phân, trả về [1 - p, p]) hoặc _softmax (đa lớp).
        raise NotImplementedError("Hãy tự cài đặt hàm predict_proba tại đây")

    # Dự đoán nhãn lớp có xác suất hậu nghiệm cao nhất.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Gọi self.predict_proba(X) và ánh xạ argmax qua self.classes_.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    print(LogisticRegression())
