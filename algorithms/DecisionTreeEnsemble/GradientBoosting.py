import numpy as np


# Mô hình Gradient Boosting hồi quy (Functional Gradient Descent khớp pseudo-residuals theo từng vòng).
class GradientBoostingRegressor:
    # Khởi tạo số cây, hệ số co cụm learning_rate, độ sâu tối đa và hàm mất mát ('squared_error'/'huber').
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, loss="squared_error", subsample=1.0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.loss = loss
        self.subsample = subsample
        self.init_pred_ = 0.0
        self.trees_ = []

    # Tính pseudo-residual r_i = -dL(y_i, F_i) / dF_i theo hàm mất mát đã chọn.
    def _negative_gradient(self, y, F):
        # Hướng dẫn:
        # 1. Với 'squared_error': r = y - F.
        # 2. Với 'huber': r = y - F nếu |y - F| <= delta, ngược lại delta * sign(y - F).
        raise NotImplementedError("Hãy tự cài đặt hàm _negative_gradient tại đây")

    # Huấn luyện tuần tự các cây hồi quy CART khớp phần dư âm gradient và cộng dồn với shrinkage.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Khởi tạo hằng số F_0 = argmin_c sum L(y_i, c) (mean(y) cho MSE) và lưu vào self.init_pred_.
        # 2. Lặp m = 1..n_estimators:
        #    a. Tính pseudo-residual r_m = _negative_gradient(y, F).
        #    b. (Tùy chọn Stochastic GBDT) lấy mẫu con không hoàn lại theo self.subsample.
        #    c. Huấn luyện cây hồi quy h_m có độ sâu max_depth khớp (X_sub, r_m_sub).
        #    d. Cập nhật F += self.learning_rate * h_m.predict(X) và lưu h_m.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán tổng cộng dồn F_M(x) = F_0 + sum_m lr * h_m(x).
    def predict(self, X):
        # Hướng dẫn:
        # 1. Khởi tạo preds = np.full(X.shape[0], self.init_pred_) và cộng dồn self.learning_rate * tree.predict(X).
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


# Mô hình Gradient Boosting phân loại nhị phân tối ưu hóa Log-Loss (Binary Cross-Entropy) với cập nhật Newton tại lá.
class GradientBoostingClassifier:
    # Khởi tạo số cây, tốc độ học shrinkage và độ sâu tối đa từng cây.
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.init_log_odds_ = 0.0
        self.trees_ = []

    # Huấn luyện cây khớp phần dư xác suất y - p và cập nhật giá trị lá theo bước Newton một bậc.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Khởi tạo log-odds F_0 = log(p_bar / (1 - p_bar)) với p_bar = clip(mean(y), 1e-6, 1 - 1e-6).
        # 2. Lặp m = 1..n_estimators:
        #    a. Tính xác suất p = sigmoid(F) và pseudo-residual r = y - p.
        #    b. Khớp cây hồi quy độ sâu max_depth lên r để chia vùng lá R_jm.
        #    c. Tính lại giá trị mỗi lá bằng bước Newton: gamma_jm = sum(r_i) / sum(p_i * (1 - p_i) + 1e-12).
        #    d. Cập nhật F += learning_rate * h_m(X).
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Trả về xác suất lớp dương sigmoid(F_M(x)).
    def predict_proba(self, X):
        # Hướng dẫn:
        # 1. Cộng dồn log-odds từ self.init_log_odds_ và các cây, sau đó áp dụng sigmoid ổn định.
        raise NotImplementedError("Hãy tự cài đặt hàm predict_proba tại đây")

    # Dự đoán nhãn nhị phân {0, 1} với ngưỡng 0.5.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Trả về (self.predict_proba(X) >= 0.5).astype(int).
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    print(GradientBoostingRegressor(), GradientBoostingClassifier())
