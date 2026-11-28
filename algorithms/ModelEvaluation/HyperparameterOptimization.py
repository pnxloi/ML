import numpy as np

# Tối ưu hóa siêu tham số bằng tìm kiếm ngẫu nhiên (Randomized Search Cross-Validation).
class RandomSearch:
    # Khởi tạo mô hình ước lượng, không gian phân phối siêu tham số, số lượt thử n_iter và số fold cv.
    def __init__(self, estimator=None, param_distributions=None, n_iter=10, cv=3):
        self.estimator = estimator
        self.param_distributions = param_distributions or {}
        self.n_iter = n_iter
        self.cv = cv
        self.best_params_ = None
        self.best_score_ = -np.inf

    # Lấy mẫu ngẫu nhiên các cấu hình siêu tham số và đánh giá qua kiểm thực chéo CV.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Lặp qua n_iter vòng thử nghiệm:
        #    a. Lấy mẫu ngẫu nhiên một bộ tham số từ param_distributions.
        #    b. Đánh giá điểm trung bình của bộ tham số qua K-Fold Cross-Validation.
        #    c. Nếu điểm số > best_score_: cập nhật best_score_ và best_params_.
        # 2. Huấn luyện lại mô hình tốt nhất trên toàn bộ dữ liệu (X, y).
        # 3. Lưu trữ kết quả tối ưu.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")


if __name__ == "__main__":
    rs = RandomSearch(n_iter=5)
    print('RandomSearch initialized successfully.')
