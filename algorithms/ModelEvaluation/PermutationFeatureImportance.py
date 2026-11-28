import numpy as np

# Đo độ quan trọng của đặc trưng bằng mức suy giảm hiệu năng mô hình khi hoán vị ngẫu nhiên giá trị đặc trưng.
class PermutationFeatureImportance:
    # Khởi tạo mô hình ước lượng, hàm đánh giá điểm số và số lần hoán vị ngẫu nhiên trên mỗi đặc trưng.
    def __init__(self, estimator=None, scoring_func=None, n_repeats=5):
        self.estimator = estimator
        self.scoring_func = scoring_func
        self.n_repeats = n_repeats
        self.importances_mean_ = None

    # Tính mức độ suy giảm điểm số đánh giá khi xáo trộn từng cột đặc trưng.
    def compute_importance(self, X, y):
        # Hướng dẫn:
        # 1. Tính điểm số cơ sở (baseline score) trên tập dữ liệu gốc (X, y).
        # 2. Với mỗi cột đặc trưng j từ 0 đến n_features - 1:
        #    a. Lặp n_repeats lần:
        #       Tạo bản sao X_permuted, xáo trộn ngẫu nhiên thứ tự các giá trị trong cột j.
        #       Tính điểm số trên tập dữ liệu đã xáo trộn.
        #    b. Độ quan trọng của đặc trưng j là hiệu số: baseline_score - trung bình(permuted_scores).
        # 3. Lưu điểm quan trọng trung bình vào importances_mean_ và trả về.
        raise NotImplementedError("Hãy tự cài đặt hàm compute_importance tại đây")


if __name__ == "__main__":
    pfi = PermutationFeatureImportance(n_repeats=3)
    print('PermutationFeatureImportance initialized successfully.')
