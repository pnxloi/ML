import numpy as np


# Công cụ tính cận độ phức tạp mẫu (Sample Complexity) và cận tổng quát hóa trong khung lý thuyết PAC & VC-Dimension.
class PACSampleComplexity:
    # Khởi tạo sai số tổng quát hóa mục tiêu epsilon và xác suất thất bại delta (độ tin cậy 1 - delta).
    def __init__(self, epsilon=0.05, delta=0.05):
        self.epsilon = epsilon
        self.delta = delta

    # Cận mẫu cho không gian giả thuyết hữu hạn |H| trong trường hợp khả thi (Realizable) và bất khả tri (Agnostic).
    def finite_hypothesis_bound(self, hypothesis_size, agnostic=True):
        # Hướng dẫn:
        # 1. Realizable: ceil((1 / epsilon) * (log(|H|) + log(1 / delta))).
        # 2. Agnostic (từ Bất đẳng thức Hoeffding + Union Bound): ceil((1 / (2 * epsilon^2)) * (log(2 * |H|) + log(1 / delta))).
        raise NotImplementedError("Hãy tự cài đặt hàm finite_hypothesis_bound tại đây")

    # Cận lỗi tổng quát hóa VC cho lớp giả thuyết vô hạn có chiều Vapnik-Chervonenkis d_vc trên N mẫu.
    def vc_generalization_gap(self, vc_dim, n_samples):
        # Hướng dẫn:
        # 1. Áp dụng bổ đề Sauer-Shelah: trả về sqrt((8 / N) * (d_vc * log(2 * e * N / d_vc) + log(4 / delta))).
        raise NotImplementedError("Hãy tự cài đặt hàm vc_generalization_gap tại đây")


# Bộ ước lượng Monte Carlo cho Độ phức tạp Rademacher Thực nghiệm R_hat_S(H) phụ thuộc trực tiếp vào mẫu dữ liệu.
class EmpiricalRademacherEstimator:
    # Khởi tạo số lần rút vector biến Rademacher sigma in {-1, +1}^N và seed ngẫu nhiên.
    def __init__(self, n_trials=200, random_state=None):
        self.n_trials = n_trials
        self.random_state = random_state

    # Ước lượng R_hat_S(H) = E_sigma[sup_{h in H} (1/N) sum_i sigma_i h(x_i)] từ ma trận đầu ra H_outputs (M_hyp, N).
    def estimate(self, hypothesis_outputs):
        # Hướng dẫn:
        # 1. Lấy kích thước (M, N) = hypothesis_outputs.shape.
        # 2. Lặp self.n_trials lần: rút vector sigma ngẫu nhiên đều trong {-1, +1}^N,
        #    tính giá trị tương quan cực đại np.max((hypothesis_outputs @ sigma) / N).
        # 3. Trả về trung bình cộng qua n_trials lượt rút (cộng cận tổng quát hóa 2*R_hat + 3*sqrt(log(2/delta)/(2N))).
        raise NotImplementedError("Hãy tự cài đặt hàm estimate tại đây")


if __name__ == "__main__":
    print(PACSampleComplexity(), EmpiricalRademacherEstimator())
