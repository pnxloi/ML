import numpy as np

# Thuật toán K-Nearest Neighbors dùng cho phân loại và hồi quy dựa trên láng giềng.
class KNN:
    # Khởi tạo số lượng láng giềng k và loại tác vụ (classification/regression).
    def __init__(self, k=3, task='classification'):
        self.k = k
        self.task = task
        self.X_train = None
        self.y_train = None

    # Lưu trữ tập dữ liệu huấn luyện vào bộ nhớ mô hình.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Lưu X, y dưới dạng numpy array.
        # 2. Kiểm tra tính tương thích số chiều.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán nhãn hoặc giá trị cho các điểm dữ liệu mới.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính khoảng cách Euclid từ mỗi điểm trong X đến toàn bộ điểm trong X_train.
        # 2. Chọn ra k láng giềng gần nhất có khoảng cách nhỏ nhất.
        # 3. Nếu task == 'classification': bầu chọn nhãn xuất hiện nhiều nhất (Majority Vote).
        # 4. Nếu task == 'regression': tính trung bình giá trị mục tiêu của k láng giềng.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    knn = KNN(k=3)
    print('KNN initialized successfully.')
