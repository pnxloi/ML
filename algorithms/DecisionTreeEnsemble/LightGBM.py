import numpy as np

# Thuật toán LightGBM tăng tốc bằng Histogram-based learning và chiến lược phát triển cây theo lá (Leaf-wise).
class LightGBM:
    # Khởi tạo số cây, tốc độ học, số nút lá tối đa num_leaves và giới hạn độ sâu.
    def __init__(self, n_estimators=100, learning_rate=0.1, num_leaves=31, max_depth=-1):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.trees = []

    # Huấn luyện cây LightGBM theo chiến lược Leaf-wise (chọn nút có Loss giảm nhiều nhất để phân chia tiếp).
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Rời rạc hóa các đặc trưng liên tục vào các bin histogram cố định (ví dụ 256 bins).
        # 2. Tại mỗi bước phát triển cây, chọn lá có mức giảm tổn thất lớn nhất trong số tất cả các lá hiện hành.
        # 3. Phân chia lá đã chọn thành 2 lá con.
        # 4. Dừng khi đạt num_leaves hoặc điều kiện dừng khác.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán giá trị cho tập mẫu mới.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính tổng dự đoán của các cây lá.
        # 2. Trả về kết quả.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    lgb = LightGBM(num_leaves=15)
    print('LightGBM initialized successfully.')
