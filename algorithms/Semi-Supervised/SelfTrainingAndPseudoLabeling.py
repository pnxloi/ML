import numpy as np


# Thuật toán Self-Training lặp gán nhãn giả cho các mẫu không nhãn có độ tin cậy vượt ngưỡng threshold.
class SelfTrainingClassifier:
    # Khởi tạo bộ phân loại cơ sở (có predict_proba), ngưỡng tin cậy, số vòng lặp tối đa và số mẫu tối đa mỗi vòng.
    def __init__(self, base_estimator, threshold=0.9, max_iters=10, k_best=None):
        self.base_estimator = base_estimator
        self.threshold = threshold
        self.max_iters = max_iters
        self.k_best = k_best

    # Huấn luyện lặp trên tập có nhãn (y != -1) mở rộng dần bằng các nhãn giả có độ tin cậy cao.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Tách tập có nhãn (y != -1) và tập chưa nhãn (y == -1).
        # 2. Lặp tối đa self.max_iters:
        #    a. Khớp self.base_estimator trên tập có nhãn hiện tại.
        #    b. Dự đoán xác suất trên tập chưa nhãn: lấy max_proba và nhãn ứng viên y_hat.
        #    c. Chọn mẫu thỏa max_proba >= self.threshold (hoặc top k_best cân bằng theo lớp tránh confirmation bias).
        #    d. Gộp vào tập huấn luyện; dừng sớm nếu không có mẫu mới hoặc hết mẫu chưa nhãn.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán nhãn lớp bằng self.base_estimator đã tinh chỉnh.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Trả về self.base_estimator.predict(X).
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


# Huấn luyện Pseudo-Labeling (Lee 2013) kết hợp mất mát có giám sát và mất mát nhãn giả với lịch trọng số alpha(t).
class PseudoLabelingTrainer:
    # Khởi tạo mô hình có khả năng tối ưu gradient, ngưỡng tin cậy, hệ số alpha_max và lịch ramp-up (t1, t2).
    def __init__(self, model, threshold=0.95, alpha_max=1.0, t1=10, t2=60):
        self.model = model
        self.threshold = threshold
        self.alpha_max = alpha_max
        self.t1 = t1
        self.t2 = t2

    # Tính hệ số trọng số alpha(t) tăng tuyến tính từ 0 lên alpha_max trong giai đoạn [t1, t2] tránh lệch sớm.
    def _alpha_schedule(self, epoch):
        # Hướng dẫn:
        # 1. Nếu epoch < t1 trả về 0.0; nếu epoch >= t2 trả về alpha_max; ngược lại nội suy tuyến tính.
        raise NotImplementedError("Hãy tự cài đặt hàm _alpha_schedule tại đây")

    # Thực hiện một epoch tối ưu hàm mục tiêu kết hợp L_sup(X_L, y_L) + alpha(t) * L_pseudo(X_U, y_hat_U).
    def train_epoch(self, X_labeled, y_labeled, X_unlabeled, epoch):
        # Hướng dẫn:
        # 1. Tính dự đoán trên X_unlabeled ở chế độ dừng gradient (stop-gradient), lọc mẫu có max_prob >= threshold.
        # 2. Tính tổng mất mát L_sup + _alpha_schedule(epoch) * L_unsup và cập nhật trọng số self.model.
        raise NotImplementedError("Hãy tự cài đặt hàm train_epoch tại đây")


if __name__ == "__main__":
    print(SelfTrainingClassifier(None), PseudoLabelingTrainer(None))
