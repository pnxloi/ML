import numpy as np

# Tối ưu hóa Bayesian sử dụng mô hình thay thế quá trình Gauss (Gaussian Process) và hàm thu nạp Acquisition Function.
class BayesianOptimization:
    # Khởi tạo hàm mục tiêu target_func, giới hạn miền tìm kiếm bounds, số bước lặp và loại hàm thu nạp (EI / UCB).
    def __init__(self, target_func=None, bounds=None, n_iter=25, acq='ei'):
        self.target_func = target_func
        self.bounds = bounds or []
        self.n_iter = n_iter
        self.acq = acq
        self.X_sample = []
        self.y_sample = []

    # Tính giá trị hàm thu nạp (Expected Improvement hoặc Upper Confidence Bound).
    def acquisition_function(self, X_candidate, gp_model):
        # Hướng dẫn:
        # 1. Dự đoán kỳ vọng mu và độ lệch chuẩn sigma từ mô hình GP tại X_candidate.
        # 2. Nếu acq == 'ei': tính toán xác suất và mức cải thiện kỳ vọng so với giá trị tốt nhất hiện tại.
        # 3. Nếu acq == 'ucb': tính mu + kappa * sigma.
        # 4. Trả về giá trị hàm thu nạp.
        raise NotImplementedError("Hãy tự cài đặt hàm acquisition_function tại đây")

    # Thực hiện chu trình tối ưu Bayesian tuần tự tìm điểm cực trị hàm mục tiêu đắt đỏ.
    def optimize(self):
        # Hướng dẫn:
        # 1. Khởi tạo ngẫu nhiên một số điểm mẫu ban đầu và đánh giá target_func.
        # 2. Lặp qua n_iter bước:
        #    a. Khớp mô hình Gaussian Process trên các mẫu đã thu thập (X_sample, y_sample).
        #    b. Tìm điểm x_next tối đa hóa acquisition_function.
        #    c. Đánh giá giá trị thực tế y_next = target_func(x_next).
        #    d. Bổ sung (x_next, y_next) vào tập mẫu.
        # 3. Trả về điểm x và giá trị y tối ưu nhất.
        raise NotImplementedError("Hãy tự cài đặt hàm optimize tại đây")


if __name__ == "__main__":
    bo = BayesianOptimization(n_iter=10)
    print('BayesianOptimization initialized successfully.')
