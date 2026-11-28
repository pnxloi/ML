import numpy as np

# Thuật toán Adaptive Boosting (AdaBoost) kết hợp tuần tự các cây nông (Decision Stumps).
class AdaBoost:
    # Khởi tạo số lượng bộ học yếu và hệ số co learning_rate.
    def __init__(self, n_estimators=50, learning_rate=1.0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.alphas = []
        self.models = []

    # Huấn luyện tuần tự các Decision Stumps và cập nhật trọng số mẫu phân loại sai.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Khởi tạo trọng số phân phối mẫu đều w_i = 1 / N.
        # 2. Với mỗi vòng lặp m từ 1 đến n_estimators:
        #    a. Huấn luyện một Decision Stump trên tập dữ liệu có trọng số w.
        #    b. Tính sai số có trọng số error_m.
        #    c. Tính trọng số của bộ học: alpha_m = 0.5 * ln((1 - error_m) / error_m).
        #    d. Cập nhật lại trọng số mẫu: w_i = w_i * exp(-alpha_m * y_i * y_pred_i) và chuẩn hóa.
        #    e. Lưu stump và alpha_m.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Tổng hợp dự đoán có trọng số: sign(sum(alpha_m * h_m(X))).
    def predict(self, X):
        # Hướng dẫn:
        # 1. Lấy dự đoán từ từng Decision Stump.
        # 2. Nhân với trọng số alpha_m tương ứng và tính tổng.
        # 3. Trả về dấu của tổng (sign) làm nhãn dự đoán {-1, 1}.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    ada = AdaBoost(n_estimators=10)
    print('AdaBoost initialized successfully.')
