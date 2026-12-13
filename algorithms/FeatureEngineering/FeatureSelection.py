import numpy as np


# Chọn lọc đặc trưng theo phương pháp Filter (Variance Threshold, ANOVA F-test hoặc Mutual Information rời rạc).
class FilterFeatureSelector:
    # Khởi tạo tiêu chí lọc ('variance', 'anova_f', 'mutual_info'), số đặc trưng k hoặc ngưỡng threshold.
    def __init__(self, method="anova_f", k=5, threshold=0.0):
        self.method = method
        self.k = k
        self.threshold = threshold
        self.scores_ = None
        self.selected_indices_ = None

    # Tính điểm đánh giá từng đặc trưng và chọn ra tập chỉ số tối ưu.
    def fit(self, X, y=None):
        # Hướng dẫn:
        # 1. Nếu method == 'variance': tính np.var(X, axis=0) và giữ cột có var > self.threshold.
        # 2. Nếu method == 'anova_f': tính phương sai giữa nhóm MSB và trong nhóm MSW theo nhãn lớp y,
        #    suy ra thống kê F = MSB / (MSW + 1e-12) và chọn top-k cột lớn nhất.
        # 3. Nếu method == 'mutual_info': rời rạc hóa đặc trưng thành bins, tính phân phối đồng thời P(X, Y)
        #    và công thức I(X; Y) = sum P(x, y) * log(P(x, y) / (P(x)P(y))) rồi chọn top-k.
        # 4. Lưu self.scores_ và self.selected_indices_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Cắt ma trận X chỉ giữ lại các cột trong self.selected_indices_.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Trả về X[:, self.selected_indices_].
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")


# Chọn lọc đặc trưng Wrapper theo chiến lược loại trừ đệ quy (Recursive Feature Elimination - RFE).
class RecursiveFeatureElimination:
    # Khởi tạo mô hình cơ sở (cung cấp coef_ hoặc feature_importances_), số đặc trưng cần giữ và bước loại.
    def __init__(self, estimator, n_features_to_select=5, step=1):
        self.estimator = estimator
        self.n_features_to_select = n_features_to_select
        self.step = step
        self.support_ = None
        self.ranking_ = None

    # Lặp huấn luyện estimator và loại bỏ các đặc trưng có độ quan trọng nhỏ nhất.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Khởi tạo tập chỉ số đang giữ active = [0, 1, ..., d - 1] và ranking = ones(d).
        # 2. Khi len(active) > self.n_features_to_select:
        #    a. Huấn luyện self.estimator.fit(X[:, active], y).
        #    b. Lấy độ quan trọng |coef_| (hoặc feature_importances_).
        #    c. Loại bỏ min(self.step, len(active) - n_features_to_select) đặc trưng yếu nhất và cập nhật ranking_.
        # 3. Gán mặt nạ boolean self.support_ và trả về self.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Giữ lại các đặc trưng có self.support_ == True.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Trả về X[:, self.support_].
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")


# Chọn lọc đặc trưng Wrapper tuần tự tiến (SFS) hoặc tuần tự lùi (SBS) tối ưu hóa hàm chấm điểm.
class SequentialFeatureSelector:
    # Khởi tạo estimator, hàm chấm điểm scorer(y_true, y_pred), số đặc trưng k và hướng ('forward'/'backward').
    def __init__(self, estimator, scorer, n_features_to_select=5, direction="forward"):
        self.estimator = estimator
        self.scorer = scorer
        self.n_features_to_select = n_features_to_select
        self.direction = direction
        self.selected_indices_ = None

    # Tìm tập con đặc trưng tham lam theo hướng tiến (SFS) hoặc lùi (SBS).
    def fit(self, X_train, y_train, X_val, y_val):
        # Hướng dẫn:
        # 1. Nếu direction == 'forward': bắt đầu từ tập rỗng, mỗi vòng thử thêm từng đặc trưng chưa chọn
        #    và giữ đặc trưng cho điểm scorer trên (X_val, y_val) cao nhất.
        # 2. Nếu direction == 'backward': bắt đầu từ toàn bộ d đặc trưng, mỗi vòng thử bỏ 1 đặc trưng
        #    và bỏ đặc trưng làm điểm scorer trên tập validation cao nhất (ít giảm nhất).
        # 3. Dừng khi đạt self.n_features_to_select và lưu self.selected_indices_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Chiếu X lên tập đặc trưng đã chọn.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Trả về X[:, self.selected_indices_].
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")


if __name__ == "__main__":
    print(FilterFeatureSelector(), RecursiveFeatureElimination(None), SequentialFeatureSelector(None, None))
