import numpy as np

# Lựa chọn đặc trưng bằng cách loại bỏ đệ quy các đặc trưng có trọng số nhỏ nhất (RFE).
class RecursiveFeatureElimination:
    # Khởi tạo mô hình ước lượng, số đặc trưng mục tiêu và bước loại bỏ mỗi vòng.
    def __init__(self, estimator=None, n_features_to_select=None, step=1):
        self.estimator = estimator
        self.n_features_to_select = n_features_to_select
        self.step = step
        self.ranking_ = None

    # Lặp lại quá trình huấn luyện mô hình và loại bỏ các đặc trưng ít quan trọng nhất.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Khởi tạo danh sách các đặc trưng hiện hành.
        # 2. Huấn luyện self.estimator trên tập đặc trưng còn lại.
        # 3. Lấy độ quan trọng (coef_ hoặc feature_importances_).
        # 4. Loại bỏ 'step' đặc trưng có độ quan trọng thấp nhất và cập nhật ranking.
        # 5. Lặp lại cho đến khi còn đúng n_features_to_select đặc trưng.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Giữ lại các đặc trưng đã được chọn sau quá trình RFE.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Lọc các cột có ranking_ == 1 trong X.
        # 2. Trả về ma trận đặc trưng mới.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")


if __name__ == "__main__":
    rfe = RecursiveFeatureElimination(n_features_to_select=5)
    print('RecursiveFeatureElimination initialized successfully.')
