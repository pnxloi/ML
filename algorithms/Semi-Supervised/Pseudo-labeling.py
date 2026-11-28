import numpy as np

# Kỹ thuật học bán giám sát tự gán nhãn giả (Pseudo-Labeling) cho các mẫu chưa gán nhãn có độ tin cậy cao.
class PseudoLabeling:
    # Khởi tạo mô hình học cơ sở, ngưỡng xác suất gán nhãn giả threshold và số vòng lặp tối đa.
    def __init__(self, base_estimator=None, threshold=0.95, max_iters=10):
        self.base_estimator = base_estimator
        self.threshold = threshold
        self.max_iters = max_iters

    # Huấn luyện lặp lại mô hình với tập nhãn gốc bổ sung thêm các mẫu nhãn giả tự tin nhất.
    def fit(self, X_labeled, y_labeled, X_unlabeled):
        # Hướng dẫn:
        # 1. Huấn luyện base_estimator trên tập dữ liệu có nhãn (X_labeled, y_labeled).
        # 2. Lặp qua max_iters:
        #    a. Dự đoán xác suất nhãn trên tập chưa nhãn X_unlabeled.
        #    b. Lọc các mẫu có xác suất cực đại >= self.threshold.
        #    c. Gán nhãn giả cho các mẫu thỏa mãn và thêm vào tập huấn luyện.
        #    d. Huấn luyện lại mô hình trên tập kết hợp.
        #    e. Dừng nếu không còn mẫu nào vượt ngưỡng tự tin.
        # 3. Trả về mô hình hoàn thiện.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán nhãn bằng mô hình cơ sở đã được tinh chỉnh.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Trả về self.base_estimator.predict(X).
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    pl = PseudoLabeling()
    print('PseudoLabeling initialized successfully.')
