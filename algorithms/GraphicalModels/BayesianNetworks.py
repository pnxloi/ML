import numpy as np


# Mạng Bayes (Directed Acyclic Graph) biểu diễn phân phối đồng thời nhân tử hóa qua các bảng CPT.
class BayesianNetwork:
    # Khởi tạo đồ thị có hướng (danh sách đỉnh, cạnh cha->con) và từ điển bảng xác suất có điều kiện CPT.
    def __init__(self):
        self.parents_ = {}
        self.children_ = {}
        self.cpts_ = {}

    # Thêm nút biến ngẫu nhiên cùng danh sách nút cha và bảng CPT tương ứng P(X | Parents(X)).
    def add_node(self, node, parents=None, cpt=None):
        # Hướng dẫn:
        # 1. Lưu quan hệ cha -> con vào self.parents_ và self.children_ (kiểm tra không tạo chu trình DAG).
        # 2. Lưu mảng NumPy bảng CPT (đã chuẩn hóa tổng = 1 theo trục trạng thái nút) vào self.cpts_[node].
        raise NotImplementedError("Hãy tự cài đặt hàm add_node tại đây")

    # Kiểm tra độc lập có điều kiện (d-Separation) giữa hai tập biến X và Y khi biết tập chứng cứ Z bằng thuật toán Bayes-Ball.
    def is_d_separated(self, x, y, evidence_set):
        # Hướng dẫn:
        # 1. Tìm tập tổ tiên của evidence_set để xử lý chính xác cấu trúc V-structure (collider A -> C <- B).
        # 2. Duyệt đường đi có hướng (chain, fork, collider) kiểm tra đường dẫn bị chặn hay mở.
        # 3. Trả về True nếu không tồn tại đường đi hoạt động (active trail) nào giữa x và y.
        raise NotImplementedError("Hãy tự cài đặt hàm is_d_separated tại đây")

    # Suy luận chính xác phân phối hậu nghiệm P(query | evidence) bằng thuật toán khử biến (Variable Elimination).
    def query(self, query_vars, evidence=None, elimination_order=None):
        # Hướng dẫn:
        # 1. Cắt lát (reduce) các bảng CPT theo các giá trị đã quan sát trong evidence.
        # 2. Lần lượt khử từng biến ẩn theo elimination_order: nhân tất cả factor chứa biến đó rồi cộng biên (sum out).
        # 3. Nhân các factor còn lại trên query_vars và chuẩn hóa để tổng bằng 1.
        raise NotImplementedError("Hãy tự cài đặt hàm query tại đây")


if __name__ == "__main__":
    print(BayesianNetwork())
