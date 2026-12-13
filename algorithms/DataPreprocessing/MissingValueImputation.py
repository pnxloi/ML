import numpy as np


# Điền giá trị khuyết đơn biến theo từng cột độc lập (Mean, Median, Mode).
class UnivariateImputer:
    # Khởi tạo chiến lược điền khuyết ('mean', 'median' hoặc 'mode').
    def __init__(self, strategy="mean"):
        self.strategy = strategy
        self.statistics_ = None

    # Tính giá trị đại diện cho từng cột dựa trên các phần tử không bị NaN trong X.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Chuyển X sang mảng NumPy 2D kiểu float.
        # 2. Với mỗi cột j, lọc các giá trị hợp lệ (~np.isnan(X[:, j])).
        # 3. Tính mean / median / mode tương ứng theo self.strategy và lưu vào self.statistics_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Thay thế toàn bộ giá trị NaN trong X bằng self.statistics_ đã học.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Tạo bản sao X_out của X để tránh sửa dữ liệu gốc.
        # 2. Tìm mặt nạ np.isnan(X_out) và điền theo chỉ số cột từ self.statistics_.
        # 3. Trả về X_out.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")

    # Học thống kê trên X rồi điền khuyết ngay trên cùng tập X.
    def fit_transform(self, X):
        # Hướng dẫn:
        # 1. Gọi self.fit(X) rồi trả về self.transform(X).
        raise NotImplementedError("Hãy tự cài đặt hàm fit_transform tại đây")


# Điền giá trị khuyết đa biến dựa trên K láng giềng gần nhất dùng khoảng cách nan-Euclidean.
class KNNImputer:
    # Khởi tạo số láng giềng k và trọng số ('uniform' hoặc 'distance').
    def __init__(self, n_neighbors=5, weights="uniform", eps=1e-8):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.eps = eps
        self.X_fit_ = None

    # Lưu dữ liệu huấn luyện tham chiếu để tra cứu láng giềng khi biến đổi.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Chuyển X sang mảng NumPy 2D kiểu float và lưu vào self.X_fit_.
        # 2. Lưu thêm trung bình từng cột làm giá trị dự phòng nếu tất cả láng giềng đều NaN.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Tính khoảng cách nan-Euclidean giữa hai vector có thể chứa giá trị NaN.
    def _nan_euclidean_distance(self, x1, x2):
        # Hướng dẫn:
        # 1. Xác định mặt nạ các tọa độ cùng quan sát được: mask = ~np.isnan(x1) & ~np.isnan(x2).
        # 2. Nếu không có tọa độ chung, trả về np.inf.
        # 3. Chuẩn hóa theo tỷ lệ số chiều: sqrt((d / count(mask)) * sum((x1[mask] - x2[mask])**2)).
        raise NotImplementedError("Hãy tự cài đặt hàm _nan_euclidean_distance tại đây")

    # Điền các ô NaN trong X bằng trung bình (hoặc trung bình trọng số) của k láng giềng gần nhất.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Tạo bản sao X_out. Với mỗi hàng i có NaN:
        # 2. Tính khoảng cách nan-Euclidean từ hàng i tới mọi hàng trong self.X_fit_.
        # 3. Với từng cột j bị thiếu, chọn k láng giềng gần nhất có cột j khác NaN.
        # 4. Tính trung bình đều hoặc trung bình trọng số 1 / (dist + self.eps) để điền X_out[i, j].
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")


# Điền khuyết lặp theo phương trình chuỗi (MICE / Iterative Imputer) sử dụng hồi quy Ridge nội bộ.
class MICEImputer:
    # Khởi tạo số vòng lặp chuỗi, hệ số điều chuẩn Ridge và ngưỡng hội tụ.
    def __init__(self, max_iter=10, tol=1e-3, ridge_alpha=1e-2):
        self.max_iter = max_iter
        self.tol = tol
        self.ridge_alpha = ridge_alpha
        self.initial_stats_ = None

    # Khởi tạo điền khuyết ban đầu rồi lặp hồi quy từng cột có NaN theo các cột còn lại.
    def fit_transform(self, X):
        # Hướng dẫn:
        # 1. Lưu mặt nạ vị trí khuyết missing_mask = np.isnan(X).
        # 2. Khởi tạo X_imp bằng cách điền mean theo cột.
        # 3. Lặp tối đa self.max_iter vòng (round-robin qua từng cột j có giá trị khuyết):
        #    a. Tách các hàng quan sát được cột j làm tập huấn luyện (X_obs, y_obs).
        #    b. Giải hồi quy Ridge: w = solve(X_obs^T X_obs + alpha*I, X_obs^T y_obs).
        #    c. Dự đoán lại các ô bị khuyết ở cột j và cập nhật vào X_imp.
        # 4. Dừng sớm nếu chuẩn thay đổi ||X_imp - X_prev||_inf < self.tol và trả về X_imp.
        raise NotImplementedError("Hãy tự cài đặt hàm fit_transform tại đây")


if __name__ == "__main__":
    print(UnivariateImputer(), KNNImputer(), MICEImputer())
