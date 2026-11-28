import numpy as np

# Lựa chọn đặc trưng theo phương pháp lọc dựa trên ngưỡng phương sai tối thiểu.
class VarianceThreshold:
    # Khởi tạo ngưỡng phương sai tối thiểu để giữ lại đặc trưng.
    def __init__(self, threshold=0.0):
        self.threshold = threshold
        self.variances_ = None
        self.support_mask_ = None

    # Tính phương sai của từng đặc trưng và xác định các đặc trưng vượt ngưỡng.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Tính self.variances_ = np.var(X, axis=0).
        # 2. Tạo mask self.support_mask_ = self.variances_ > self.threshold.
        # 3. Trả về self.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Loại bỏ các cột đặc trưng có phương sai không vượt qua ngưỡng.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Chọn các cột trong X theo self.support_mask_.
        # 2. Trả về ma trận X đã lọc.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")


if __name__ == "__main__":
    vt = VarianceThreshold(threshold=0.1)
    print('VarianceThreshold initialized successfully.')
