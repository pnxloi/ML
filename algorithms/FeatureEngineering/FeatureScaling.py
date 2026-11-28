import numpy as np

# Chuẩn hóa dữ liệu về phân phối chuẩn có kỳ vọng bằng 0 và độ lệch chuẩn bằng 1.
class StandardScaler:
    # Khởi tạo các cờ tùy chọn chuẩn hóa kỳ vọng và độ lệch chuẩn.
    def __init__(self, with_mean=True, with_std=True):
        self.with_mean = with_mean
        self.with_std = with_std
        self.mean_ = None
        self.var_ = None

    # Tính giá trị trung bình (mean) và phương sai (variance) trên từng đặc trưng.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Ép kiểu X thành float numpy array.
        # 2. Tính self.mean_ = np.mean(X, axis=0) và self.var_ = np.var(X, axis=0).
        # 3. Trả về self.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Áp dụng công thức z = (x - mean) / std trên từng đặc trưng.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Trừ self.mean_ nếu with_mean=True.
        # 2. Chia cho np.sqrt(self.var_) nếu with_std=True (thêm epsilon tránh chia 0).
        # 3. Trả về ma trận kết quả.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")

    # Thực hiện fit sau đó biến đổi dữ liệu X.
    def fit_transform(self, X):
        # Hướng dẫn:
        # 1. Gọi self.fit(X).
        # 2. Trả về self.transform(X).
        raise NotImplementedError("Hãy tự cài đặt hàm fit_transform tại đây")


if __name__ == "__main__":
    scaler = StandardScaler()
    print('StandardScaler initialized successfully.')
