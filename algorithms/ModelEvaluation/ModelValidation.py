import numpy as np


# Chiến lược K-Fold Cross-Validation chuẩn chia dữ liệu thành K phần không giao nhau.
class KFoldCV:
    # Khởi tạo số fold K, tùy chọn xáo trộn dữ liệu và seed ngẫu nhiên.
    def __init__(self, n_splits=5, shuffle=True, random_state=None):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    # Sinh lần lượt các cặp mảng chỉ số (train_idx, val_idx) cho từng fold.
    def split(self, X, y=None):
        # Hướng dẫn:
        # 1. Tạo mảng chỉ số 0..N-1 (xáo trộn nếu shuffle=True), chia thành K phần bằng np.array_split.
        # 2. Với mỗi k: yield (hợp các phần != k, phần k).
        raise NotImplementedError("Hãy tự cài đặt hàm split tại đây")


# Chiến lược Stratified K-Fold bảo toàn tỷ lệ phân bố các lớp y trong mọi fold (tránh lệch lớp ở dữ liệu mất cân bằng).
class StratifiedKFoldCV:
    # Khởi tạo số fold K, cờ xáo trộn và seed ngẫu nhiên.
    def __init__(self, n_splits=5, shuffle=True, random_state=None):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    # Chia đều chỉ số từng lớp riêng biệt vào K fold rồi ghép lại.
    def split(self, X, y):
        # Hướng dẫn:
        # 1. Với mỗi lớp duy nhất c trong y, lấy danh sách chỉ số lớp c (xáo trộn nếu cần) và phân phối vòng tròn vào K fold.
        # 2. Yield từng cặp (train_idx, val_idx).
        raise NotImplementedError("Hãy tự cài đặt hàm split tại đây")


# Chiến lược Group K-Fold đảm bảo mọi mẫu cùng một nhóm (bệnh nhân, người dùng, phiên) không bị tách qua train và val.
class GroupKFoldCV:
    # Khởi tạo số fold K.
    def __init__(self, n_splits=5):
        self.n_splits = n_splits

    # Phân bổ các nhóm nguyên vẹn vào K fold sao cho kích thước mẫu mỗi fold cân bằng nhất.
    def split(self, X, y=None, groups=None):
        # Hướng dẫn:
        # 1. Sắp các nhóm duy nhất theo số lượng mẫu giảm dần và gán tham lam từng nhóm vào fold hiện nhỏ nhất.
        # 2. Yield từng cặp (train_idx, val_idx) bảo đảm không rò rỉ nhóm.
        raise NotImplementedError("Hãy tự cài đặt hàm split tại đây")


# Chiến lược TimeSeriesSplit mở rộng cửa sổ trượt (Expanding / Rolling Window) tôn trọng thứ tự thời gian.
class TimeSeriesSplitCV:
    # Khởi tạo số lần chia n_splits, giới hạn cửa sổ huấn luyện max_train_size và khoảng cách gap chống rò rỉ.
    def __init__(self, n_splits=5, max_train_size=None, gap=0):
        self.n_splits = n_splits
        self.max_train_size = max_train_size
        self.gap = gap

    # Sinh các cặp (train_idx, val_idx) sao cho mọi chỉ số validation luôn đứng sau train ít nhất gap bước.
    def split(self, X):
        # Hướng dẫn:
        # 1. Tính kích thước kiểm định test_size = N // (n_splits + 1).
        # 2. Với mỗi bước k: train kết thúc tại split_end - gap (cắt đầu nếu max_train_size được đặt), val là [split_end : split_end + test_size].
        raise NotImplementedError("Hãy tự cài đặt hàm split tại đây")


# Kiểm định chéo lồng nhau (Nested Cross-Validation) tách biệt đánh giá hiệu năng tổng quát (Outer) và chọn siêu tham số (Inner).
class NestedCrossValidation:
    # Khởi tạo bộ chia outer_cv, inner_cv và hàm chấm điểm scorer(y_true, y_pred).
    def __init__(self, outer_cv, inner_cv, scorer):
        self.outer_cv = outer_cv
        self.inner_cv = inner_cv
        self.scorer = scorer

    # Đánh giá không chệch quy trình chọn mô hình trên các Outer Folds.
    def evaluate(self, X, y, model_factory, param_grid):
        # Hướng dẫn:
        # 1. Với mỗi outer fold (train_out, test_out):
        #    a. Chạy inner_cv hoàn toàn bên trong (X[train_out], y[train_out]) để chọn siêu tham số tốt nhất.
        #    b. Khớp lại mô hình với siêu tham số tốt nhất trên toàn bộ train_out và chấm điểm trên test_out.
        # 2. Trả về danh sách điểm outer_scores (ước lượng không chệch hiệu năng tổng quát hóa).
        raise NotImplementedError("Hãy tự cài đặt hàm evaluate tại đây")


if __name__ == "__main__":
    print(KFoldCV(), StratifiedKFoldCV(), GroupKFoldCV(), TimeSeriesSplitCV(), NestedCrossValidation(KFoldCV(), KFoldCV(), None))
