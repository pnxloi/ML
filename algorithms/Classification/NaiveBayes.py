import numpy as np


# Gaussian Naive Bayes mô hình hóa mỗi đặc trưng liên tục theo phân phối chuẩn độc lập có điều kiện.
class GaussianNaiveBayes:
    # Khởi tạo tham số làm mịn phương sai var_smoothing tránh chia 0 và suy biến log(0).
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing
        self.classes_ = None
        self.class_log_prior_ = None
        self.theta_ = None
        self.var_ = None

    # Ước lượng tiên nghiệm lớp, kỳ vọng và phương sai của từng đặc trưng theo lớp.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Tìm các lớp duy nhất self.classes_ và tính log tiên nghiệm log(N_c / N).
        # 2. Với từng lớp c, tính mean và var từng cột trên tập X[y == c].
        # 3. Cộng epsilon = self.var_smoothing * np.max(np.var(X, axis=0)) vào toàn bộ self.var_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Tính log-xác suất đồng thời log P(y = c) + sum_j log N(x_j | mu_cj, var_cj) và dự đoán lớp.
    def predict_log_proba(self, X):
        # Hướng dẫn:
        # 1. Với từng lớp c, tính log-likelihood: -0.5 * sum(log(2*pi*var_c) + (X - mu_c)^2 / var_c).
        # 2. Cộng self.class_log_prior_[c] và chuẩn hóa bằng thủ thuật log-sum-exp.
        raise NotImplementedError("Hãy tự cài đặt hàm predict_log_proba tại đây")

    # Dự đoán nhãn lớp có xác suất hậu nghiệm lớn nhất (MAP).
    def predict(self, X):
        # Hướng dẫn:
        # 1. Trả về self.classes_[np.argmax(self.predict_log_proba(X), axis=1)].
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


# Multinomial Naive Bayes cho dữ liệu đếm/tần suất với làm mịn MAP Dirichlet (Laplace/Lidstone).
class MultinomialNaiveBayes:
    # Khởi tạo tham số tiên nghiệm Dirichlet alpha (alpha=1.0 là Laplace smoothing).
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes_ = None
        self.class_log_prior_ = None
        self.feature_log_prob_ = None

    # Ước lượng MAP cho xác suất từng từ/đặc trưng trong mỗi lớp.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Với từng lớp c, tính tổng tần suất đặc trưng N_cj = sum(X[y == c], axis=0).
        # 2. Tính log xác suất có làm mịn: log((N_cj + alpha) / (sum_j N_cj + alpha * d)).
        # 3. Lưu self.class_log_prior_ và self.feature_log_prob_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Tính điểm log hậu nghiệm bằng phép nhân ma trận X @ feature_log_prob_.T + class_log_prior_.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính joint_log_likelihood = X @ self.feature_log_prob_.T + self.class_log_prior_.
        # 2. Trả về self.classes_[np.argmax(joint_log_likelihood, axis=1)].
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


# Bernoulli Naive Bayes cho đặc trưng nhị phân (0/1) với làm mịn MAP Beta(alpha, alpha).
class BernoulliNaiveBayes:
    # Khởi tạo tham số làm mịn Beta alpha và ngưỡng nhị phân hóa binarize.
    def __init__(self, alpha=1.0, binarize=0.0):
        self.alpha = alpha
        self.binarize = binarize
        self.classes_ = None
        self.class_log_prior_ = None
        self.feature_log_prob_ = None

    # Ước lượng xác suất xuất hiện P(x_j = 1 | y = c) theo công thức MAP Beta.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Nhị phân hóa X_bin = (X > self.binarize).astype(float) nếu self.binarize is not None.
        # 2. Tính p_cj = (count(x_j=1, y=c) + alpha) / (N_c + 2 * alpha) và lưu log(p_cj).
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Tính log hậu nghiệm kể cả hạng mục vắng mặt (1 - x_j) * log(1 - p_cj).
    def predict(self, X):
        # Hướng dẫn:
        # 1. Nhị phân hóa X thành X_bin.
        # 2. Tính X_bin @ log(p).T + (1 - X_bin) @ log(1 - p).T + class_log_prior_.
        # 3. Chọn lớp có điểm cực đại.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    print(GaussianNaiveBayes(), MultinomialNaiveBayes(), BernoulliNaiveBayes())
