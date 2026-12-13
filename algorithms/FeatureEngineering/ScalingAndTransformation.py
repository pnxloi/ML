import numpy as np


# Chuẩn hóa Z-score đưa từng đặc trưng về trung bình 0 và độ lệch chuẩn 1.
class StandardScaler:
    # Khởi tạo hằng số eps tránh chia cho 0 khi đặc trưng có phương sai bằng 0.
    def __init__(self, eps=1e-8):
        self.eps = eps
        self.mean_ = None
        self.scale_ = None

    # Ước lượng trung bình và độ lệch chuẩn trên tập huấn luyện X.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Tính self.mean_ = np.mean(X, axis=0).
        # 2. Tính std = np.std(X, axis=0) và đặt scale = 1.0 ở những cột có std < self.eps.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Biến đổi X theo công thức (X - mean_) / scale_.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Kiểm tra self.mean_ đã được fit.
        # 2. Trả về (X - self.mean_) / self.scale_.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")

    # Nghịch đảo phép chuẩn hóa về thang đo ban đầu.
    def inverse_transform(self, X_scaled):
        # Hướng dẫn:
        # 1. Trả về X_scaled * self.scale_ + self.mean_.
        raise NotImplementedError("Hãy tự cài đặt hàm inverse_transform tại đây")


# Co giãn tuyến tính đặc trưng về khoảng [min_val, max_val] (mặc định [0, 1]).
class MinMaxScaler:
    # Khởi tạo khoảng đích feature_range và hằng số ổn định eps.
    def __init__(self, feature_range=(0.0, 1.0), eps=1e-8):
        self.feature_range = feature_range
        self.eps = eps
        self.data_min_ = None
        self.data_max_ = None

    # Tính giá trị nhỏ nhất và lớn nhất trên từng cột của X.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Lưu self.data_min_ = np.min(X, axis=0) và self.data_max_ = np.max(X, axis=0).
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Ánh xạ X về khoảng feature_range bằng tỷ lệ (X - min) / (max - min).
    def transform(self, X):
        # Hướng dẫn:
        # 1. Tính data_range = self.data_max_ - self.data_min_ (thay giá trị < self.eps bằng 1.0).
        # 2. X_std = (X - self.data_min_) / data_range.
        # 3. Trả về X_std * (b - a) + a với (a, b) = self.feature_range.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")


# Chuẩn hóa bền vững với ngoại lai dựa trên trung vị (median) và khoảng tứ phân vị (IQR).
class RobustScaler:
    # Khởi tạo cặp phân vị (mặc định Q1=25, Q3=75) và hằng số eps.
    def __init__(self, quantile_range=(25.0, 75.0), eps=1e-8):
        self.quantile_range = quantile_range
        self.eps = eps
        self.center_ = None
        self.scale_ = None

    # Tính trung vị và khoảng tứ phân vị IQR cho từng cột của X.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Tính self.center_ = np.median(X, axis=0).
        # 2. Tính Q_low, Q_high bằng np.percentile(X, self.quantile_range, axis=0).
        # 3. Lưu self.scale_ = Q_high - Q_low (đặt bằng 1.0 nếu < self.eps).
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Biến đổi X theo công thức (X - median) / IQR.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Trả về (X - self.center_) / self.scale_.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")


# Biến đổi lũy thừa (Box-Cox hoặc Yeo-Johnson) tối ưu tham số lambda theo Profile Log-Likelihood.
class PowerTransformer:
    # Khởi tạo phương pháp ('box-cox' cho X > 0 hoặc 'yeo-johnson' cho mọi X thực).
    def __init__(self, method="yeo-johnson", standardize=True):
        self.method = method
        self.standardize = standardize
        self.lambdas_ = None

    # Áp dụng phép biến đổi Box-Cox hoặc Yeo-Johnson cho một vector 1D với tham số lmbda.
    def _transform_1d(self, x, lmbda):
        # Hướng dẫn:
        # 1. Với Box-Cox (x > 0): (x**lmbda - 1) / lmbda nếu |lmbda| > 1e-8, ngược lại log(x).
        # 2. Với Yeo-Johnson: tách nhánh x >= 0 và x < 0, dùng np.log1p/np.expm1 để ổn định số học.
        raise NotImplementedError("Hãy tự cài đặt hàm _transform_1d tại đây")

    # Ước lượng lambda tối ưu cho từng cột bằng tìm kiếm cực đại Profile Log-Likelihood.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Với mỗi cột j, tối đa hóa hàm mục tiêu:
        #    -(N/2) * log(Var(x_trans)) + (lmbda - 1) * sum(log(x)) (Box-Cox)
        #    hoặc cộng phần Jacobian log|x_i + 1| * sign(x_i) (Yeo-Johnson).
        # 2. Tìm lambda tối ưu trên lưới/tìm kiếm tam phân (golden-section) và lưu vào self.lambdas_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Áp dụng phép biến đổi lũy thừa với self.lambdas_ (và chuẩn hóa nếu standardize=True).
    def transform(self, X):
        # Hướng dẫn:
        # 1. Biến đổi từng cột j bằng _transform_1d(X[:, j], self.lambdas_[j]).
        # 2. Nếu self.standardize=True, chuẩn hóa Z-score theo thống kê tập huấn luyện.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")


# Biến đổi phân vị ánh xạ từng đặc trưng về phân phối Uniform hoặc Normal bằng ECDF thực nghiệm.
class QuantileTransformer:
    # Khởi tạo số mốc phân vị và phân phối đích ('uniform' hoặc 'normal').
    def __init__(self, n_quantiles=1000, output_distribution="uniform"):
        self.n_quantiles = n_quantiles
        self.output_distribution = output_distribution
        self.quantiles_ = None
        self.references_ = None

    # Lưu bảng mốc phân vị thực nghiệm cho từng cột trên tập huấn luyện X.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Tạo lưới self.references_ = np.linspace(0, 1, min(self.n_quantiles, X.shape[0])).
        # 2. Tính self.quantiles_ = np.quantile(X, self.references_, axis=0).
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Nội suy tuyến tính ECDF (và ánh xạ ngược Gaussian CDF nếu output_distribution='normal').
    def transform(self, X):
        # Hướng dẫn:
        # 1. Với từng cột j, dùng np.interp(X[:, j], self.quantiles_[:, j], self.references_) ước lượng u in [0, 1].
        # 2. Kẹp u trong [1e-7, 1 - 1e-7] nếu cần chuyển sang phân phối chuẩn (xấp xỉ nghịch đảo erf/Phi^{-1}).
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")


if __name__ == "__main__":
    print(StandardScaler(), MinMaxScaler(), RobustScaler(), PowerTransformer(), QuantileTransformer())
