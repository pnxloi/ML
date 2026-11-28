import numpy as np

# Thuật toán eXtreme Gradient Boosting tối ưu hóa hàm mục tiêu bậc hai có điều chuẩn L1/L2.
class XGBoost:
    # Khởi tạo số lượng cây, learning rate, độ sâu và các hệ số điều chuẩn lambda (L2), alpha (L1).
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, reg_lambda=1.0, reg_alpha=0.0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.trees = []

    # Huấn luyện cây XGBoost dựa trên xấp xỉ Taylor bậc hai (đạo hàm bậc 1 g_i và bậc 2 h_i).
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Tính gradient bậc 1 (g_i) và Hessian bậc 2 (h_i) của hàm mất mát cho từng mẫu.
        # 2. Xây dựng cây dựa trên tiêu chí tối đa hóa Gain cấu trúc (Split Gain):
        #    Gain = 0.5 * [ G_L^2/(H_L + lambda) + G_R^2/(H_R + lambda) - G^2/(H + lambda) ] - gamma.
        # 3. Tính trọng số tối ưu tại mỗi lá: w* = - G / (H + lambda).
        # 4. Thêm cây vào mô hình và cập nhật dự đoán.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Tổng hợp dự đoán từ các cây XGBoost có co learning_rate.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính tổng dự đoán từ tất cả các cây.
        # 2. Áp dụng hàm kích hoạt liên kết nếu cần và trả về kết quả.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    xgb = XGBoost(n_estimators=10)
    print('XGBoost initialized successfully.')
