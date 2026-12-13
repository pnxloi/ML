import numpy as np


# Bộ phân loại AdaBoost (Forward Stagewise Additive Modeling với Exponential Loss và Decision Stumps).
class AdaBoostClassifier:
    # Khởi tạo số bộ học yếu n_estimators và tốc độ học learning_rate (shrinkage).
    def __init__(self, n_estimators=50, learning_rate=1.0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.stumps_ = []
        self.alphas_ = []

    # Tìm Decision Stump (cây sâu 1) tối thiểu hóa tổng trọng số lỗi phân loại trên phân phối w.
    def _fit_weighted_stump(self, X, y, sample_weights):
        # Hướng dẫn:
        # 1. Duyệt mọi đặc trưng j và ngưỡng t (kèm cực tính polarity in {+1, -1}).
        # 2. Tính lỗi có trọng số err = sum(sample_weights[pred != y]).
        # 3. Trả về stump tốt nhất (feature, threshold, polarity) và lỗi tối thiểu err.
        raise NotImplementedError("Hãy tự cài đặt hàm _fit_weighted_stump tại đây")

    # Huấn luyện chuỗi bộ học yếu cập nhật trọng số mẫu theo hàm mũ sau mỗi vòng.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Ánh xạ nhãn y về {-1, +1} và khởi tạo phân phối đều w_i = 1 / N.
        # 2. Lặp m = 1..n_estimators:
        #    a. Tìm stump tối ưu trên w và kẹp err trong [1e-10, 1 - 1e-10]; dừng nếu err >= 0.5.
        #    b. Tính trọng số mô hình alpha_m = 0.5 * learning_rate * log((1 - err) / err).
        #    c. Cập nhật w_i <- w_i * exp(-alpha_m * y_i * h_m(x_i)) và chuẩn hóa w /= sum(w).
        # 3. Lưu stump và alpha_m vào self.stumps_, self.alphas_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Kết hợp tuyến tính có trọng số H(x) = sign(sum_m alpha_m h_m(x)).
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính tổng có trọng số dự đoán của từng stump và lấy dấu np.sign.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    print(AdaBoostClassifier())
