import math
import numpy as np
from algorithms.base import BaseEstimator, TransformerMixin


# Chuẩn hóa Z-score đưa từng đặc trưng về trung bình 0 và độ lệch chuẩn 1.
class StandardScaler(BaseEstimator, TransformerMixin):
    # Khởi tạo ngưỡng eps tránh chia cho 0 với cột hằng số.
    def __init__(self, eps=1e-8):
        self.eps = eps
        self.mean_ = None
        self.scale_ = None

    # Ước lượng trung bình và độ lệch chuẩn theo từng cột.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        self.scale_ = np.where(std < self.eps, 1.0, std)
        return self

    # Chuẩn hóa X theo trung bình và độ lệch chuẩn đã học.
    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    # Khôi phục dữ liệu về thang đo gốc.
    def inverse_transform(self, X_scaled):
        return np.asarray(X_scaled, dtype=float) * self.scale_ + self.mean_


# Co giãn tuyến tính từng đặc trưng về khoảng đích feature_range.
class MinMaxScaler(BaseEstimator, TransformerMixin):
    # Khởi tạo khoảng đích (a, b) và ngưỡng eps.
    def __init__(self, feature_range=(0.0, 1.0), eps=1e-8):
        self.feature_range = feature_range
        self.eps = eps
        self.data_min_ = None
        self.data_max_ = None

    # Tìm giá trị nhỏ nhất và lớn nhất từng cột trên tập huấn luyện.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.data_min_ = np.min(X, axis=0)
        self.data_max_ = np.max(X, axis=0)
        return self

    # Ánh xạ X về khoảng feature_range.
    def transform(self, X):
        X = np.asarray(X, dtype=float)
        span = self.data_max_ - self.data_min_
        span = np.where(span < self.eps, 1.0, span)
        a, b = self.feature_range
        return ((X - self.data_min_) / span) * (b - a) + a


# Chuẩn hóa bền vững với ngoại lai dựa trên trung vị và khoảng tứ phân vị IQR.
class RobustScaler(BaseEstimator, TransformerMixin):
    # Khởi tạo cặp phân vị và ngưỡng eps.
    def __init__(self, quantile_range=(25.0, 75.0), eps=1e-8):
        self.quantile_range = quantile_range
        self.eps = eps
        self.center_ = None
        self.scale_ = None

    # Ước lượng trung vị và IQR cho từng cột.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.center_ = np.median(X, axis=0)
        q_low, q_high = np.percentile(X, self.quantile_range, axis=0)
        iqr = q_high - q_low
        self.scale_ = np.where(iqr < self.eps, 1.0, iqr)
        return self

    # Chuẩn hóa X theo trung vị và IQR đã học.
    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.center_) / self.scale_


# Biến đổi lũy thừa Box-Cox hoặc Yeo-Johnson tối ưu lambda theo Profile Log-Likelihood.
class PowerTransformer(BaseEstimator, TransformerMixin):
    # Khởi tạo phương pháp ('yeo-johnson' hoặc 'box-cox') và cờ chuẩn hóa Z-score.
    def __init__(self, method="yeo-johnson", standardize=True):
        self.method = method
        self.standardize = standardize
        self.lambdas_ = None
        self.scaler_ = StandardScaler()

    # Áp dụng phép biến đổi lũy thừa 1D ứng với tham số lmbda.
    def _transform_1d(self, x, lmbda):
        if self.method == "box-cox":
            if np.any(x <= 0):
                raise ValueError("Box-Cox yêu cầu toàn bộ giá trị dương.")
            if abs(lmbda) < 1e-8:
                return np.log(x)
            return (np.power(x, lmbda) - 1.0) / lmbda

        out = np.empty_like(x, dtype=float)
        pos = x >= 0
        neg = ~pos
        if abs(lmbda) < 1e-8:
            out[pos] = np.log1p(x[pos])
        else:
            out[pos] = (np.power(x[pos] + 1.0, lmbda) - 1.0) / lmbda
        if abs(lmbda - 2.0) < 1e-8:
            out[neg] = -np.log1p(-x[neg])
        else:
            out[neg] = -(np.power(-x[neg] + 1.0, 2.0 - lmbda) - 1.0) / (2.0 - lmbda)
        return out

    # Tính Profile Log-Likelihood cho một giá trị lambda ứng viên trên cột x.
    def _log_likelihood(self, x, lmbda):
        x_t = self._transform_1d(x, lmbda)
        var = np.var(x_t)
        if var <= 1e-15 or not np.isfinite(var):
            return -np.inf
        n = x.shape[0]
        if self.method == "box-cox":
            jac = (lmbda - 1.0) * np.sum(np.log(x))
        else:
            jac = (lmbda - 1.0) * np.sum(np.sign(x) * np.log1p(np.abs(x)))
        return -0.5 * n * np.log(var) + jac

    # Tìm lambda cực đại hóa Profile Log-Likelihood bằng lưới thô kết hợp tinh chỉnh tỷ lệ vàng.
    def _optimize_lambda(self, x):
        grid = np.linspace(-2.0, 2.0, 41)
        scores = [self._log_likelihood(x, l) for l in grid]
        best_i = int(np.argmax(scores))
        a = grid[max(0, best_i - 1)]
        b = grid[min(len(grid) - 1, best_i + 1)]
        phi = (math.sqrt(5.0) - 1.0) / 2.0
        for _ in range(30):
            c = b - phi * (b - a)
            d = a + phi * (b - a)
            if self._log_likelihood(x, c) > self._log_likelihood(x, d):
                b = d
            else:
                a = c
        return 0.5 * (a + b)

    # Ước lượng lambda tối ưu cho từng cột trên X.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lambdas_ = np.array([self._optimize_lambda(X[:, j]) for j in range(X.shape[1])])
        if self.standardize:
            X_t = np.column_stack([self._transform_1d(X[:, j], self.lambdas_[j]) for j in range(X.shape[1])])
            self.scaler_.fit(X_t)
        return self

    # Áp dụng biến đổi lũy thừa (và chuẩn hóa nếu được bật).
    def transform(self, X):
        X = np.asarray(X, dtype=float)
        X_t = np.column_stack([self._transform_1d(X[:, j], self.lambdas_[j]) for j in range(X.shape[1])])
        return self.scaler_.transform(X_t) if self.standardize else X_t


# Biến đổi phân vị ánh xạ từng đặc trưng về phân phối Uniform hoặc Normal bằng ECDF thực nghiệm.
class QuantileTransformer(BaseEstimator, TransformerMixin):
    # Khởi tạo số mốc phân vị và phân phối đích ('uniform' hoặc 'normal').
    def __init__(self, n_quantiles=1000, output_distribution="uniform"):
        self.n_quantiles = n_quantiles
        self.output_distribution = output_distribution
        self.references_ = None
        self.quantiles_ = None

    # Xấp xỉ hàm phân vị chuẩn ngược Phi^{-1}(p) bằng công thức Acklam độ chính xác cao.
    @staticmethod
    def _norm_ppf(p):
        p = np.clip(p, 1e-7, 1.0 - 1e-7)
        a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
             1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
        b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
             6.680131188771972e01, -1.328068155288572e01]
        c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
             -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
        d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
             3.754408661907416e00]
        plow, phigh = 0.02425, 1.0 - 0.02425
        out = np.empty_like(p)
        low = p < plow
        high = p > phigh
        mid = ~(low | high)
        if np.any(low):
            q = np.sqrt(-2.0 * np.log(p[low]))
            out[low] = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
        if np.any(mid):
            q = p[mid] - 0.5
            r = q * q
            out[mid] = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
        if np.any(high):
            q = np.sqrt(-2.0 * np.log(1.0 - p[high]))
            out[high] = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
        return out

    # Lưu bảng mốc phân vị thực nghiệm theo từng cột.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n_q = min(self.n_quantiles, X.shape[0])
        self.references_ = np.linspace(0.0, 1.0, n_q)
        self.quantiles_ = np.quantile(X, self.references_, axis=0)
        return self

    # Nội suy ECDF ánh xạ X về phân phối Uniform hoặc Normal.
    def transform(self, X):
        X = np.asarray(X, dtype=float)
        out = np.column_stack([
            np.interp(X[:, j], self.quantiles_[:, j], self.references_)
            for j in range(X.shape[1])
        ])
        return self._norm_ppf(out) if self.output_distribution == "normal" else out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.exp(rng.normal(size=(50, 2)))
    print("Standard:", StandardScaler().fit_transform(X).mean(axis=0).round(3))
    print("MinMax:", MinMaxScaler().fit_transform(X).min(axis=0), MinMaxScaler().fit_transform(X).max(axis=0))
    print("Robust:", RobustScaler().fit_transform(X).shape)
    print("Power:", PowerTransformer().fit_transform(X).shape)
    print("Quantile:", QuantileTransformer(output_distribution="normal").fit_transform(X).shape)
