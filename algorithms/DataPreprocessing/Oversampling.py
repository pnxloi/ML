import numpy as np

# Kỹ thuật sinh mẫu tổng hợp cho lớp thiểu số (Synthetic Minority Over-sampling Technique).
class SMOTE:
    # Khởi tạo số láng giềng k và tỷ lệ cân bằng dữ liệu.
    def __init__(self, k_neighbors=5, sampling_strategy=1.0):
        self.k_neighbors = k_neighbors
        self.sampling_strategy = sampling_strategy

    # Sinh các mẫu tổng hợp cho lớp thiểu số để cân bằng phân bố nhãn.
    def fit_resample(self, X, y):
        # Hướng dẫn:
        # 1. Tách các mẫu thuộc lớp thiểu số và đa số.
        # 2. Tính số lượng mẫu tổng hợp cần tạo thêm dựa trên self.sampling_strategy.
        # 3. Với mỗi mẫu lớp thiểu số, tìm k láng giềng gần nhất cùng lớp.
        # 4. Chọn ngẫu nhiên láng giềng, tạo điểm mới: x_new = x + lambda * (x_neighbor - x) với lambda in [0, 1].
        # 5. Nối các điểm mới vào X và y rồi trả về.
        raise NotImplementedError("Hãy tự cài đặt hàm fit_resample tại đây")


if __name__ == "__main__":
    smote = SMOTE(k_neighbors=5)
    print('SMOTE initialized successfully.')
