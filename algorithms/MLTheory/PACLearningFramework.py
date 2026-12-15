import math
import numpy as np


# Công cụ tính cận độ phức tạp mẫu (Sample Complexity) và khoảng cách tổng quát hóa trong khung PAC & VC-Dimension.
class PACSampleComplexity:
    # Khởi tạo sai số tổng quát hóa mục tiêu epsilon và xác suất thất bại delta.
    def __init__(self, epsilon=0.05, delta=0.05):
        self.epsilon = epsilon
        self.delta = delta

    # Tính số mẫu tối thiểu cho lớp giả thuyết hữu hạn |H| trong chế độ Realizable hoặc Agnostic (Hoeffding).
    def finite_hypothesis_bound(self, hypothesis_size, agnostic=True):
        if agnostic:
            return int(math.ceil((1.0 / (2.0 * self.epsilon ** 2)) * (math.log(2.0 * hypothesis_size) + math.log(1.0 / self.delta))))
        return int(math.ceil((1.0 / self.epsilon) * (math.log(hypothesis_size) + math.log(1.0 / self.delta))))

    # Tính cận trên khoảng cách tổng quát hóa theo chiều VC (Bổ đề Sauer-Shelah) trên n_samples mẫu.
    def vc_generalization_gap(self, vc_dim, n_samples):
        term = vc_dim * math.log(max(2.0 * math.e * n_samples / max(vc_dim, 1), 1.0)) + math.log(4.0 / self.delta)
        return float(math.sqrt((8.0 / n_samples) * max(term, 0.0)))


# Bộ ước lượng Monte Carlo cho Độ phức tạp Rademacher Thực nghiệm R_hat_S(H) phụ thuộc trực tiếp vào mẫu dữ liệu.
class EmpiricalRademacherEstimator:
    # Khởi tạo số lần rút vector biến Rademacher sigma in {-1, +1}^N và seed ngẫu nhiên.
    def __init__(self, n_trials=200, random_state=None):
        self.n_trials = n_trials
        self.random_state = random_state

    # Ước lượng R_hat_S(H) = E_sigma[sup_{h in H} (1/N) sum_i sigma_i h(x_i)] từ ma trận đầu ra (M_hyp, N).
    def estimate(self, hypothesis_outputs):
        H = np.asarray(hypothesis_outputs, dtype=float)
        n = H.shape[1]
        rng = np.random.default_rng(self.random_state)
        sigmas = rng.choice([-1.0, 1.0], size=(n, self.n_trials))
        corrs = (H @ sigmas) / n
        return float(np.mean(np.max(corrs, axis=0)))


if __name__ == "__main__":
    pac = PACSampleComplexity(epsilon=0.05, delta=0.05)
    print("PAC Finite (Agnostic):", pac.finite_hypothesis_bound(1000), "VC gap:", round(pac.vc_generalization_gap(5, 2000), 4))
    H_out = np.random.default_rng(0).choice([-1.0, 1.0], size=(20, 100))
    print("Empirical Rademacher:", round(EmpiricalRademacherEstimator(200, 0).estimate(H_out), 4))
