import numpy as np

# Rừng ngẫu nhiên (Random Forest) kết hợp kỹ thuật Bagging và chọn tập con đặc trưng ngẫu nhiên.
class RandomForest:
    # Khởi tạo số lượng cây, độ sâu tối đa và số đặc trưng lấy mẫu ngẫu nhiên tại mỗi nút.
    def __init__(self, n_estimators=100, max_depth=10, min_samples_split=2, max_features='sqrt'):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.trees = []

    # Huấn luyện tập hợp cây ngẫu nhiên từ các mẫu con Bootstrap.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Lặp qua n_estimators lần:
        #    a. Lấy mẫu có hoàn lại (Bootstrap sample) từ tập huấn luyện (X, y).
        #    b. Khởi tạo một cây quyết định CART.
        #    c. Huấn luyện cây trên mẫu bootstrap với tập con đặc trưng ngẫu nhiên tại mỗi lần rẽ nhánh.
        #    d. Thêm cây vào danh sách self.trees.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Tổng hợp dự đoán của tất cả các cây bằng phương pháp bầu chọn đa số hoặc trung bình.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Lấy kết quả dự đoán từ từng cây trong self.trees.
        # 2. Thực hiện Majority Vote cho bài toán phân loại hoặc tính trung bình cho hồi quy.
        # 3. Trả về mảng dự đoán cuối cùng.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    rf = RandomForest(n_estimators=10)
    print('RandomForest initialized successfully.')
