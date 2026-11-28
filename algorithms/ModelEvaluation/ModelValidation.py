import numpy as np

# Kỹ thuật kiểm thực chéo K-Fold (Cross-Validation) chia dữ liệu thành k tập con không trùng lặp.
class KFoldValidation:
    # Khởi tạo số phần phân chia n_splits, cờ xáo trộn shuffle và hạt giống ngẫu nhiên.
    def __init__(self, n_splits=5, shuffle=True, random_state=42):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    # Sinh lần lượt các chỉ số tập huấn luyện (train indices) và tập kiểm tra (test indices).
    def split(self, X, y=None):
        # Hướng dẫn:
        # 1. Xác định số lượng mẫu N = len(X).
        # 2. Tạo mảng chỉ số [0, 1, ..., N-1], xáo trộn nếu shuffle=True.
        # 3. Chia mảng chỉ số thành n_splits phần gần bằng nhau.
        # 4. Trong mỗi fold, chọn 1 phần làm test_idx và (n_splits - 1) phần còn lại làm train_idx.
        # 5. Yield cặp (train_idx, test_idx).
        raise NotImplementedError("Hãy tự cài đặt hàm split tại đây")


if __name__ == "__main__":
    kf = KFoldValidation(n_splits=5)
    print('KFoldValidation initialized successfully.')
