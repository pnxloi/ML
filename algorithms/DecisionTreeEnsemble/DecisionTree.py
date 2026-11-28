import numpy as np

# Cây quyết định tổng quát hỗ trợ tiêu chí Entropy và Gini Impurity.
class DecisionTree:
    # Khởi tạo số mẫu tối thiểu để phân tách, độ sâu tối đa và tiêu chí đo độ vẩn đục.
    def __init__(self, min_samples_split=2, max_depth=100, criterion='gini'):
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.criterion = criterion
        self.root = None

    # Xây dựng cây quyết định từ tập dữ liệu huấn luyện.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Khởi tạo thuật toán phân chia đệ quy từ gốc (depth = 0).
        # 2. Tìm đặc trưng và ngưỡng cắt tối ưu làm giảm độ vẩn đục nhiều nhất.
        # 3. Tạo nút con trái và phải, tiếp tục đệ quy cho đến khi thỏa mãn điều kiện dừng.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán nhãn cho các mẫu trong X bằng cách duyệt cây từ gốc.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Với mỗi mẫu trong X, duyệt qua các nút điều kiện đến khi chạm nút lá.
        # 2. Trả về nhãn hoặc giá trị lưu tại nút lá tương ứng.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    dt = DecisionTree(max_depth=5)
    print('DecisionTree initialized successfully.')
