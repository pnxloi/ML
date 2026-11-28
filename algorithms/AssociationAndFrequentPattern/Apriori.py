import numpy as np

# Thuật toán Apriori khai phá tập mục phổ biến và sinh luật kết hợp dựa trên nguyên lý Monotonicity.
class Apriori:
    # Khởi tạo ngưỡng độ hỗ trợ tối thiểu (min_support) và độ tin cậy tối thiểu (min_confidence).
    def __init__(self, min_support=0.5, min_confidence=0.7):
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.frequent_itemsets_ = {}

    # Tìm tất cả các tập mục phổ biến có support >= min_support.
    def fit(self, transactions):
        # Hướng dẫn:
        # 1. Tìm các tập 1-itemset có support >= min_support.
        # 2. Lặp k từ 2:
        #    a. Sinh các ứng viên k-itemset từ tập (k-1)-itemset phổ biến (Candidate Generation).
        #    b. Tỉa bớt các ứng viên chứa tập con không phổ biến (Pruning).
        #    c. Đếm tần suất xuất hiện và giữ lại các tập đạt min_support.
        # 3. Lưu toàn bộ tập mục phổ biến vào frequent_itemsets_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Sinh các luật kết hợp (A -> B) thỏa mãn ngưỡng min_confidence.
    def generate_rules(self):
        # Hướng dẫn:
        # 1. Với mỗi tập mục phổ biến có từ 2 phần tử trở lên:
        #    a. Tạo các tập con không rỗng A và phần bù B = Itemset \ A.
        #    b. Tính confidence = support(Itemset) / support(A).
        #    c. Nếu confidence >= min_confidence, lưu luật A -> B kèm độ tin cậy và Lift.
        # 2. Trả về danh sách các luật kết hợp.
        raise NotImplementedError("Hãy tự cài đặt hàm generate_rules tại đây")


if __name__ == "__main__":
    ap = Apriori(min_support=0.3)
    print('Apriori initialized successfully.')
