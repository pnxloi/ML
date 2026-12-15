from itertools import product
import math
import numpy as np
from algorithms.GraphicalModels.GaussianProcess import GaussianProcessRegressor


# Tìm kiếm Lưới (Grid Search) vét cạn toàn bộ tích Descartes không gian siêu tham số.
class GridSearch:
    # Khởi tạo từ điển lưới tham số và hàm đánh giá objective_fn(params) cần cực đại hóa.
    def __init__(self, param_grid, objective_fn):
        self.param_grid = param_grid
        self.objective_fn = objective_fn
        self.best_params_ = None
        self.best_score_ = -np.inf

    # Đánh giá mọi tổ hợp tham số trên lưới và trả về (best_params_, best_score_).
    def search(self):
        keys = list(self.param_grid.keys())
        for combo in product(*(self.param_grid[k] for k in keys)):
            params = dict(zip(keys, combo))
            score = float(self.objective_fn(params))
            if score > self.best_score_:
                self.best_score_ = score
                self.best_params_ = params
        return self.best_params_, self.best_score_


# Tìm kiếm Ngẫu nhiên (Random Search) lấy mẫu độc lập trên không gian siêu tham số.
class RandomSearch:
    # Khởi tạo từ điển phân phối/danh sách ứng viên, hàm mục tiêu, số lượt thử và seed.
    def __init__(self, param_distributions, objective_fn, n_iter=20, random_state=None):
        self.param_distributions = param_distributions
        self.objective_fn = objective_fn
        self.n_iter = n_iter
        self.random_state = random_state
        self.best_params_ = None
        self.best_score_ = -np.inf

    # Lấy mẫu ngẫu nhiên n_iter cấu hình và trả về cấu hình đạt điểm cao nhất.
    def search(self):
        rng = np.random.default_rng(self.random_state)
        for _ in range(self.n_iter):
            params = {}
            for k, dist in self.param_distributions.items():
                params[k] = dist(rng) if callable(dist) else dist[int(rng.integers(0, len(dist)))]
            score = float(self.objective_fn(params))
            if score > self.best_score_:
                self.best_score_ = score
                self.best_params_ = params
        return self.best_params_, self.best_score_


# Tối ưu hóa Bayes dùng GaussianProcessRegressor làm Surrogate Model kết hợp hàm thu nhận EI hoặc GP-UCB.
class BayesianOptimization:
    # Khởi tạo miền tìm kiếm bounds [(lo, hi), ...], loại acquisition ('ei'/'ucb'), xi, beta, số bước và seed.
    def __init__(self, bounds, acquisition="ei", xi=0.01, beta=2.0, n_init=5, n_iters=20, random_state=None):
        self.bounds = np.asarray(bounds, dtype=float)
        self.acquisition = acquisition
        self.xi = xi
        self.beta = beta
        self.n_init = n_init
        self.n_iters = n_iters
        self.random_state = random_state
        self.X_obs_ = None
        self.y_obs_ = None

    # Tính hàm mật độ chuẩn phi(z) và phân phối tích lũy chuẩn Phi(z) bằng math.erf.
    @staticmethod
    def _norm_pdf_cdf(z):
        pdf = np.exp(-0.5 * z ** 2) / math.sqrt(2.0 * math.pi)
        cdf = 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))
        return pdf, cdf

    # Tính giá trị hàm thu nhận Expected Improvement (EI) hoặc GP-UCB.
    def _acquisition_value(self, mu, sigma, y_best):
        if self.acquisition == "ucb":
            return mu + math.sqrt(self.beta) * sigma
        imp = mu - y_best - self.xi
        z = np.where(sigma > 1e-12, imp / np.maximum(sigma, 1e-12), 0.0)
        pdf, cdf = self._norm_pdf_cdf(z)
        return np.where(sigma > 1e-12, imp * cdf + sigma * pdf, 0.0)

    # Vòng lặp tối ưu Bayes cực đại hóa hàm hộp đen objective_fn(x).
    def maximize(self, objective_fn):
        rng = np.random.default_rng(self.random_state)
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        X_obs = [rng.uniform(lo, hi) for _ in range(self.n_init)]
        y_obs = [float(objective_fn(x)) for x in X_obs]

        for _ in range(self.n_iters):
            X_arr = np.array(X_obs)
            y_arr = np.array(y_obs)
            gp = GaussianProcessRegressor(length_scale=0.5, signal_var=1.0, noise_var=1e-4).fit(X_arr, y_arr)
            cands = rng.uniform(lo, hi, size=(300, self.bounds.shape[0]))
            mu, std = gp.predict(cands, return_std=True)
            x_next = cands[int(np.argmax(self._acquisition_value(mu, std, float(np.max(y_arr)))))]
            X_obs.append(x_next)
            y_obs.append(float(objective_fn(x_next)))

        self.X_obs_ = np.array(X_obs)
        self.y_obs_ = np.array(y_obs)
        best_i = int(np.argmax(self.y_obs_))
        return self.X_obs_[best_i], float(self.y_obs_[best_i])


if __name__ == "__main__":
    print("Grid:", GridSearch({"a": [1, 2, 3]}, lambda p: -(p["a"] - 2) ** 2).search())
    print("Random:", RandomSearch({"a": lambda r: float(r.uniform(0, 4))}, lambda p: -(p["a"] - 2) ** 2, 15, 0).search())
    bo_x, bo_y = BayesianOptimization([(0.0, 4.0)], n_init=4, n_iters=12, random_state=0).maximize(lambda x: -float((x[0] - 2.3) ** 2))
    print("BO best:", np.round(bo_x, 3), round(bo_y, 4))
