import numpy as np

# Cấu trúc dữ liệu KD-Tree tăng tốc độ tìm kiếm láng giềng gần nhất trong không gian đa chiều.
class KDTree:
    # Khởi tạo kích thước nút lá tối đa leaf_size.
    def __init__(self, leaf_size=30):
        self.leaf_size = leaf_size
        self.tree_ = None

    # Xây dựng đệ quy cây KD-Tree bằng cách phân chia theo trục tọa độ (axis = depth % n_dims).
    def build(self, X, depth=0):
        # Hướng dẫn:
        # 1. Nếu số điểm <= leaf_size, tạo nút lá chứa danh sách điểm.
        # 2. Chọn trục phân tách axis = depth % n_dims.
        # 3. Sắp xếp các điểm theo trục axis và lấy điểm trung vị (median).
        # 4. Gọi đệ quy build cho nửa trái và nửa phải của không gian.
        raise NotImplementedError("Hãy tự cài đặt hàm build tại đây")

    # Tìm k láng giềng gần nhất với điểm truy vấn x.
    def query(self, x, k=1):
        # Hướng dẫn:
        # 1. Duyệt xuống cây để tìm nút lá chứa x.
        # 2. Cập nhật danh sách k điểm gần nhất và bán kính tốt nhất hiện tại.
        # 3. Quay lui kiểm tra xem hình cầu khoảng cách có cắt siêu phẳng phân tách không, nếu có thì duyệt nhánh đối diện.
        # 4. Trả về khoảng cách và chỉ số của k láng giềng gần nhất.
        raise NotImplementedError("Hãy tự cài đặt hàm query tại đây")


if __name__ == "__main__":
    tree = KDTree()
    print('KDTree initialized successfully.')
