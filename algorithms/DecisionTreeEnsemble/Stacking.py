import numpy as np


# Mô hình Stacking (Stacked Generalization) tạo đặc trưng Out-of-Fold bằng K-Fold CV để huấn luyện Meta-learner.
class StackingEnsemble:
    # Khởi tạo danh sách mô hình cấp 0 base_models, mô hình cấp 1 meta_model và số fold K.
    def __init__(self, base_models, meta_model, n_folds=5, use_proba=False, passthrough=False, random_state=None):
        self.base_models = base_models
        self.meta_model = meta_model
        self.n_folds = n_folds
        self.use_proba = use_proba
        self.passthrough = passthrough
        self.random_state = random_state
        self.fitted_base_models_ = []

    # Tạo ma trận dự đoán Out-of-Fold (OOF) không rò rỉ dữ liệu rồi khớp meta_model.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Chia chỉ số 0..N-1 thành self.n_folds fold (ngẫu nhiên theo random_state).
        # 2. Khởi tạo ma trận Z_oof kích thước (N, M_meta).
        # 3. Với từng mô hình cơ sở m và từng fold k:
        #    a. Khớp bản sao mô hình m trên các fold != k, dự đoán (predict hoặc predict_proba) lên fold k -> điền Z_oof.
        # 4. Huấn luyện lại mỗi mô hình cơ sở trên toàn bộ (X, y) và lưu vào self.fitted_base_models_.
        # 5. Ghép X vào Z_oof nếu passthrough=True rồi gọi self.meta_model.fit(Z_meta, y).
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Sinh đặc trưng meta từ các mô hình cấp 0 đã huấn luyện rồi dự đoán qua meta_model.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Thu thập dự đoán của từng mô hình trong self.fitted_base_models_ trên X và ghép cột thành Z_test.
        # 2. Ghép thêm X nếu self.passthrough=True và trả về self.meta_model.predict(Z_test).
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    print(StackingEnsemble(base_models=[], meta_model=None))
