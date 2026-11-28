import numpy as np

# Mạng Bayes biểu diễn cấu trúc phụ thuộc xác suất có hướng không chu trình (DAG).
class BayesianNetwork:
    # Khởi tạo danh sách các cạnh có hướng đại diện mối quan hệ cha-con (structure).
    def __init__(self, structure=None):
        self.structure = structure or []
        self.cpds_ = {}

    # Thêm bảng phân phối xác suất có điều kiện (CPD) cho biến mục tiêu.
    def add_cpd(self, variable, cpd_table):
        # Hướng dẫn:
        # 1. Lưu bảng CPD vào self.cpds_[variable].
        # 2. Kiểm tra tính chuẩn hóa xác suất của bảng.
        raise NotImplementedError("Hãy tự cài đặt hàm add_cpd tại đây")

    # Thực hiện suy luận xác suất P(query_var | evidence) bằng loại bỏ biến (Variable Elimination).
    def infer(self, query_var, evidence=None):
        # Hướng dẫn:
        # 1. Lọc các bảng CPD liên quan tới query_var và evidence.
        # 2. Cố định các biến quan sát trong evidence.
        # 3. Triệt tiêu (sum out) lần lượt các biến ẩn không quan tâm.
        # 4. Nhân các nhân tử còn lại và chuẩn hóa xác suất tổng bằng 1.
        # 5. Trả về phân phối xác suất của query_var.
        raise NotImplementedError("Hãy tự cài đặt hàm infer tại đây")


if __name__ == "__main__":
    bn = BayesianNetwork()
    print('BayesianNetwork initialized successfully.')
