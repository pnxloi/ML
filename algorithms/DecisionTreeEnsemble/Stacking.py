import numpy as np

# Kỹ thuật kết hợp mô hình Stacking sử dụng Out-of-Fold predictions để huấn luyện Meta-Learner.
class Stacking:
    # Khởi tạo danh sách các mô hình cơ sở base_models, mô hình cấp cao meta_model và số fold cv.
    def __init__(self, base_models=None, meta_model=None, cv=5):
        self.base_models = base_models or []
        self.meta_model = meta_model
        self.cv = cv

    # Huấn luyện các mô hình cơ sở qua K-Fold để tạo đặc trưng meta, sau đó huấn luyện Meta-Learner.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Chia tập dữ liệu thành K phần (K-Fold cross-validation).
        # 2. Với mỗi mô hình cơ sở:
        #    a. Dự đoán out-of-fold trên từng fold kiểm tra.
        #    b. Huấn luyện lại mô hình trên toàn bộ dữ liệu X, y.
        # 3. Ghép các dự đoán out-of-fold thành ma trận đặc trưng mới S.
        # 4. Huấn luyện self.meta_model trên (S, y).
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán bằng cách đưa đầu ra của các mô hình cơ sở vào Meta-Learner.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Lấy kết quả dự đoán của từng base model trên X.
        # 2. Ghép nối thành ma trận meta S_test.
        # 3. Trả về self.meta_model.predict(S_test).
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    stacking = Stacking(cv=3)
    print('Stacking initialized successfully.')
