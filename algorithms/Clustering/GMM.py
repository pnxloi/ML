import numpy as np


# Mô hình Hỗn hợp Gaussian (GMM) huấn luyện bằng thuật toán EM ổn định số học (Log-Sum-Exp + reg_covar).
class GaussianMixtureModel:
    # Khởi tạo số thành phần K, số vòng EM tối đa, ngưỡng hội tụ và hệ số điều chuẩn hiệp phương sai tránh suy biến.
    def __init__(self, n_components=3, max_iters=200, tol=1e-4, reg_covar=1e-6, random_state=None):
        self.n_components = n_components
        self.max_iters = max_iters
        self.tol = tol
        self.reg_covar = reg_covar
        self.random_state = random_state
        self.weights_ = None      # pi_k (K,)
        self.means_ = None        # mu_k (K, d)
        self.covariances_ = None  # Sigma_k (K, d, d)

    # Tính log mật độ đa biến log N(X | mu_k, Sigma_k) dùng phân rã Cholesky ổn định số học.
    def _log_gaussian_pdf(self, X, mean, cov):
        # Hướng dẫn:
        # 1. Phân rã Cholesky L = np.linalg.cholesky(cov + self.reg_covar * I).
        # 2. Tính log|Sigma| = 2 * sum(log(diag(L))) và khoảng cách Mahalanobis bằng giải tam giác L z = (X - mean)^T.
        # 3. Trả về -0.5 * (d * log(2*pi) + log_det + sum(z**2, axis=0)).
        raise NotImplementedError("Hãy tự cài đặt hàm _log_gaussian_pdf tại đây")

    # E-step: tính ma trận trách nhiệm hậu nghiệm gamma_nk và tổng log-likelihood bằng log-sum-exp.
    def _e_step(self, X):
        # Hướng dẫn:
        # 1. Tính log_prob[n, k] = log(pi_k) + _log_gaussian_pdf(x_n, mu_k, Sigma_k).
        # 2. Áp dụng log-sum-exp theo trục k để tính log_norm[n] và log_resp = log_prob - log_norm[:, None].
        # 3. Trả về (np.exp(log_resp), np.sum(log_norm)).
        raise NotImplementedError("Hãy tự cài đặt hàm _e_step tại đây")

    # M-step: cập nhật trọng số pha trộn pi_k, kỳ vọng mu_k và hiệp phương sai Sigma_k + reg_covar * I.
    def _m_step(self, X, resp):
        # Hướng dẫn:
        # 1. Tính N_k = sum_n resp[n, k] + 1e-10; pi_k = N_k / N; mu_k = (resp[:, k] @ X) / N_k.
        # 2. Tính Sigma_k = ((X - mu_k).T @ (resp[:, k][:, None] * (X - mu_k))) / N_k + self.reg_covar * np.eye(d).
        raise NotImplementedError("Hãy tự cài đặt hàm _m_step tại đây")

    # Khớp GMM bằng vòng lặp EM tăng dần hàm cận dưới ELBO cho tới khi log-likelihood hội tụ.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Khởi tạo means_ (ngẫu nhiên hoặc K-Means), weights_ đều 1/K, covariances_ bằng cov(X).
        # 2. Lặp _e_step và _m_step; dừng khi |ll_new - ll_old| < self.tol.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Tính tiêu chí chọn mô hình BIC = -2 * log_likelihood + p * log(N) để xác định số cụm K phù hợp.
    def bic(self, X):
        # Hướng dẫn:
        # 1. Đếm số tham số tự do p = (K - 1) + K*d + K*d*(d + 1)/2 và tính -2 * LL(X) + p * log(N).
        raise NotImplementedError("Hãy tự cài đặt hàm bic tại đây")

    # Dự đoán phân phối xác suất mềm P(z = k | x) và nhãn cụm cứng argmax.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Gọi self._e_step(X) lấy resp và trả về np.argmax(resp, axis=1).
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    print(GaussianMixtureModel())
