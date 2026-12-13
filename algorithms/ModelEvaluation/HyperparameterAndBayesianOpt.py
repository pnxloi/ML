import numpy as np


# Tìm kiếm Lưới (Grid Search) vét cạn toàn bộ tích Descartes không gian siêu tham số.
class GridSearch:
    # Khởi tạo từ điển lưới tham số param_grid và hàm đánh giá objective_fn(params) cần cực đại hóa.
    def __init__(self, param_grid, objective_fn):
        self.param_grid = param_grid
        self.objective_fn = objective_fn
        self.best_params_ = None
        self.best_score_ = -np.inf

    # Đánh giá mọi cấu hình trên lưới và lưu cấu hình đạt điểm cao nhất.
    def search(self):
        # Hướng dẫn:
        # 1. Sinh tất cả tổ hợp từ self.param_grid (dùng itertools.product hoặc đệ quy).
        # 2. Chạy self.objective_fn(params) cho từng cấu hình và cập nhật best_params_, best_score_.
        raise NotImplementedError("Hãy tự cài đặt hàm search tại đây")


# Tìm kiếm Ngẫu nhiên (Random Search) hiệu quả hơn Grid Search khi bài toán có chiều hiệu dụng (Effective Dimensionality) thấp.
class RandomSearch:
    # Khởi tạo không gian phân phối tham số param_distributions, hàm mục tiêu, số lượt thử n_iter và seed.
    def __init__(self, param_distributions, objective_fn, n_iter=20, random_state=None):
        self.param_distributions = param_distributions
        self.objective_fn = objective_fn
        self.n_iter = n_iter
        self.random_state = random_state
        self.best_params_ = None
        self.best_score_ = -np.inf

    # Lấy mẫu độc lập n_iter cấu hình từ param_distributions và chọn cấu hình tốt nhất.
    def search(self):
        # Hướng dẫn:
        # 1. Lặp self.n_iter lần: rút ngẫu nhiên từng tham số (từ danh sách hoặc hàm phân phối/log-uniform).
        # 2. Đánh giá self.objective_fn(params) và cập nhật best_params_, best_score_.
        raise NotImplementedError("Hãy tự cài đặt hàm search tại đây")


# Tối ưu hóa Bayes (Bayesian Optimization) dùng Gaussian Process làm Surrogate Model và hàm thu nhận EI hoặc GP-UCB.
class BayesianOptimization:
    # Khởi tạo miền tìm kiếm bounds [(low, high), ...], loại acquisition ('ei'/'ucb'), hệ số thăm dò xi/beta và số bước.
    def __init__(self, bounds, acquisition="ei", xi=0.01, beta=2.0, n_init=5, n_iters=25, random_state=None):
        self.bounds = np.asarray(bounds, dtype=float)
        self.acquisition = acquisition
        self.xi = xi
        self.beta = beta
        self.n_init = n_init
        self.n_iters = n_iters
        self.random_state = random_state
        self.X_obs_ = []
        self.y_obs_ = []

    # Tính giá trị hàm thu nhận Expected Improvement (EI) hoặc Upper Confidence Bound (GP-UCB) từ (mu, sigma).
    def _acquisition_value(self, mu, sigma, y_best):
        # Hướng dẫn:
        # 1. Nếu acquisition == 'ucb': trả về mu + sqrt(self.beta) * sigma.
        # 2. Nếu acquisition == 'ei': tính Z = (mu - y_best - xi) / (sigma + 1e-12),
        #    EI = (mu - y_best - xi) * Phi(Z) + sigma * phi(Z) (đặt = 0 ở nơi sigma <= 1e-12).
        raise NotImplementedError("Hãy tự cài đặt hàm _acquisition_value tại đây")

    # Vòng lặp tối ưu Bayes: khởi tạo n_init điểm, lặp khớp GP surrogate -> cực đại hóa Acquisition -> đánh giá hàm thật.
    def maximize(self, objective_fn):
        # Hướng dẫn:
        # 1. Đánh giá n_init điểm ngẫu nhiên (hoặc Latin Hypercube) trong self.bounds lưu vào X_obs_, y_obs_.
        # 2. Lặp n_iters vòng:
        #    a. Khớp Gaussian Process Regressor (RBF/Matérn + Cholesky) lên (X_obs_, y_obs_).
        #    b. Tìm x_next cực đại hóa _acquisition_value trên lưới ứng viên ngẫu nhiên / đa khởi tạo.
        #    c. Đánh giá y_next = objective_fn(x_next) và bổ sung vào (X_obs_, y_obs_).
        # 3. Trả về (x_best, y_best).
        raise NotImplementedError("Hãy tự cài đặt hàm maximize tại đây")


if __name__ == "__main__":
    print(GridSearch({}, None), RandomSearch({}, None), BayesianOptimization([(0.0, 1.0)]))
