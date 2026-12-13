import numpy as np


# Cấu trúc cây KD-Tree phân hoạch không gian theo siêu phẳng vuông góc trục tọa độ để truy vấn k-NN.
class KDTree:
    # Khởi tạo kích thước lá leaf_size và gốc cây.
    def __init__(self, leaf_size=16):
        self.leaf_size = leaf_size
        self.root_ = None
        self.X_ = None

    # Xây dựng đệ quy cây KD-Tree bằng cách chia đôi tại trung vị theo trục xoay vòng (hoặc phương sai lớn nhất).
    def build(self, X):
        # Hướng dẫn:
        # 1. Lưu self.X_ = X; tạo hàm đệ quy _build_node(indices, depth).
        # 2. Nếu len(indices) <= self.leaf_size: trả về nút lá chứa indices.
        # 3. Chọn trục axis = depth % d (hoặc trục có spread lớn nhất), tìm điểm trung vị bằng np.argpartition.
        # 4. Chia thành nhánh trái/phải và lưu (axis, split_val, left, right) vào nút nội bộ.
        raise NotImplementedError("Hãy tự cài đặt hàm build tại đây")

    # Truy vấn k láng giềng gần nhất cho một điểm x bằng duyệt nhánh ưu tiên và tỉa nhánh siêu phẳng.
    def query(self, x, k=1):
        # Hướng dẫn:
        # 1. Duy trì hàng đợi ưu tiên (max-heap kích thước k) lưu (khoảng_cách_lớn_nhất, chỉ_số).
        # 2. Đi xuống nhánh gần x trước dựa trên x[axis] <= split_val.
        # 3. Khi quay lui: chỉ duyệt nhánh còn lại nếu |x[axis] - split_val| < bán_kính_hiện_tại (hoặc heap chưa đủ k).
        # 4. Trả về danh sách (distances, indices) đã sắp tăng dần.
        raise NotImplementedError("Hãy tự cài đặt hàm query tại đây")


# Cấu trúc cây Ball Tree phân hoạch không gian bằng các siêu cầu lồng nhau, hiệu quả hơn KD-Tree ở chiều trung bình.
class BallTree:
    # Khởi tạo kích thước lá leaf_size và gốc cây.
    def __init__(self, leaf_size=16):
        self.leaf_size = leaf_size
        self.root_ = None
        self.X_ = None

    # Xây dựng đệ quy cây Ball Tree bằng cách tính tâm, bán kính và tách theo trục trải rộng lớn nhất.
    def build(self, X):
        # Hướng dẫn:
        # 1. Với tập con điểm hiện tại, tính tâm center = mean(X_sub, axis=0) và radius = max(||x - center||_2).
        # 2. Nếu số điểm <= self.leaf_size: tạo nút lá.
        # 3. Chọn chiều có biên độ (max - min) lớn nhất, tách tại trung vị thành 2 siêu cầu con đệ quy.
        raise NotImplementedError("Hãy tự cài đặt hàm build tại đây")

    # Truy vấn k-NN dùng bất đẳng thức tam giác: tỉa nhánh nếu dist(x, center) - radius >= best_k_dist.
    def query(self, x, k=1):
        # Hướng dẫn:
        # 1. Duy trì max-heap kích thước k lưu k điểm gần nhất tìm được.
        # 2. Tính khoảng cách cận dưới tới siêu cầu: lower_bound = max(0, ||x - node.center|| - node.radius).
        # 3. Bỏ qua toàn bộ cây con nếu lower_bound >= bán_kính_heap; ngược lại ưu tiên duyệt nhánh có tâm gần hơn trước.
        # 4. Trả về (distances, indices).
        raise NotImplementedError("Hãy tự cài đặt hàm query tại đây")


if __name__ == "__main__":
    print(KDTree(), BallTree())
