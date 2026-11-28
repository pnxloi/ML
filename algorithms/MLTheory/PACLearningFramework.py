import numpy as np

# Khung lý thuyết học xấp xỉ đúng với xác suất cao PAC (Probably Approximately Correct Learning).
class PACLearningFramework:
    # Khởi tạo sai số tối đa cho phép epsilon và xác suất thất bại tối đa delta.
    def __init__(self, epsilon=0.1, delta=0.05):
        self.epsilon = epsilon
        self.delta = delta

    # Tính số lượng mẫu tối thiểu m cần thiết cho không gian giả thuyết hữu hạn H thỏa mãn tính chất PAC: m >= (1 / eps) * (ln(|H|) + ln(1 / delta)).
    def sample_complexity_finite_H(self, size_H):
        # Hướng dẫn:
        # 1. Tính m = (1.0 / self.epsilon) * (np.log(size_H) + np.log(1.0 / self.delta)).
        # 2. Trả về trần số nguyên ceil(m).
        raise NotImplementedError("Hãy tự cài đặt hàm sample_complexity_finite_H tại đây")

    # Tính chặn trên sai số tổng quát hóa dựa trên sai số thực nghiệm và kích thước không gian giả thuyết.
    def generalization_bound(self, m, size_H):
        # Hướng dẫn:
        # 1. Tính epsilon_bound = (1.0 / m) * (np.log(size_H) + np.log(1.0 / self.delta)).
        # 2. Trả về epsilon_bound.
        raise NotImplementedError("Hãy tự cài đặt hàm generalization_bound tại đây")


if __name__ == "__main__":
    pac = PACLearningFramework(epsilon=0.05, delta=0.01)
    m = pac.sample_complexity_finite_H(size_H=1000)
    print(f'Mẫu tối thiểu cần thiết theo PAC: {m}')
