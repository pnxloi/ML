import numpy as np


# Cây quyết định ID3 cho đặc trưng rời rạc tối đa hóa Information Gain dựa trên Entropy Shannon.
class ID3DecisionTree:
    # Khởi tạo độ sâu tối đa và số mẫu tối thiểu để phân tách nút.
    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree_ = None

    # Tính Entropy H(S) = -sum_c p_c log2(p_c) của vector nhãn y.
    def _entropy(self, y):
        # Hướng dẫn:
        # 1. Đếm tần suất từng lớp bằng np.unique(y, return_counts=True), tính p = counts / len(y).
        # 2. Trả về -np.sum(p * np.log2(p + 1e-12)).
        raise NotImplementedError("Hãy tự cài đặt hàm _entropy tại đây")

    # Xây dựng cây ID3 đệ quy theo thuộc tính rời rạc có Information Gain lớn nhất.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Dừng nếu nút thuần nhất, hết thuộc tính, đạt max_depth hoặc len(y) < min_samples_split -> trả về lá đa số.
        # 2. Tính IG(S, A) = H(S) - sum_v (|S_v|/|S|) H(S_v) cho mọi thuộc tính chưa dùng.
        # 3. Chọn thuộc tính tốt nhất, tách dữ liệu theo từng giá trị rời rạc v và gọi đệ quy xây cây con.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán nhãn cho tập mẫu rời rạc X bằng cách đi theo các nhánh từ gốc tới lá.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Với từng mẫu x, duyệt cây self.tree_; nếu gặp giá trị chưa thấy lúc train thì trả về nhãn mặc định của nút.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


# Cây quyết định C4.5 khắc phục thiên vị nhiều giá trị của ID3 bằng Gain Ratio và hỗ trợ đặc trưng liên tục.
class C45DecisionTree:
    # Khởi tạo độ sâu tối đa và số mẫu tối thiểu mỗi nhánh.
    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree_ = None

    # Tính Gain Ratio = Information Gain / Split Information cho một phép chia.
    def _gain_ratio(self, y, subsets):
        # Hướng dẫn:
        # 1. Tính Information Gain từ Entropy cha và tổng có trọng số Entropy các tập con.
        # 2. Tính SplitInfo = -sum_k (|S_k|/|S|) log2(|S_k|/|S|).
        # 3. Trả về IG / (SplitInfo + 1e-12) (lọc các phép chia có IG >= trung bình theo đúng chuẩn C4.5).
        raise NotImplementedError("Hãy tự cài đặt hàm _gain_ratio tại đây")

    # Xây dựng cây C4.5 hỗ trợ tìm ngưỡng nhị phân tốt nhất cho cột liên tục và Gain Ratio.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Với cột liên tục: sắp xếp giá trị, thử các điểm giữa ngưỡng và tính Gain Ratio.
        # 2. Chọn đặc trưng/ngưỡng đạt Gain Ratio cực đại để phân tách đệ quy và lưu vào self.tree_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Duyệt cây C4.5 để dự đoán nhãn cho tập mẫu X.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Duyệt từng mẫu x qua điều kiện ngưỡng <= threshold hoặc nhánh rời rạc cho tới nút lá.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


# Cây quyết định nhị phân CART cho cả Phân loại (Gini/Entropy) và Hồi quy (MSE) kèm tỉa cành Cost-Complexity.
class CARTDecisionTree:
    # Khởi tạo bài toán ('classification'/'regression'), tiêu chí impurity, max_depth và hệ số tỉa ccp_alpha.
    def __init__(self, task="classification", criterion="gini", max_depth=None, min_samples_split=2, ccp_alpha=0.0):
        self.task = task
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.ccp_alpha = ccp_alpha
        self.tree_ = None

    # Tính độ bất thuần của một nút (Gini, Entropy hoặc phương sai MSE).
    def _impurity(self, y):
        # Hướng dẫn:
        # 1. 'gini': 1 - sum(p_c^2); 'entropy': -sum(p_c log2(p_c)); 'mse': np.var(y).
        raise NotImplementedError("Hãy tự cài đặt hàm _impurity tại đây")

    # Tìm cặp (feature_idx, threshold) tối đa hóa độ giảm bất thuần Delta I trong O(N log N) mỗi cột.
    def _best_split(self, X, y):
        # Hướng dẫn:
        # 1. Duyệt từng cột j, sắp xếp theo X[:, j] và cập nhật tích lũy thống kê trái/phải theo 1 lần quét.
        # 2. Tính Impurity Reduction và chọn cặp (j*, t*) tốt nhất.
        raise NotImplementedError("Hãy tự cài đặt hàm _best_split tại đây")

    # Thực hiện tỉa cành hậu xử lý Weakest-Link Cost-Complexity Pruning với tham số ccp_alpha.
    def _prune_cost_complexity(self, node, total_samples):
        # Hướng dẫn:
        # 1. Tính lỗi tái thay thế R(t) tại nút t và tổng lỗi lá R(T_t) của cây con gốc t.
        # 2. Tính alpha_eff = (R(t) - R(T_t)) / (|leaves(T_t)| - 1).
        # 3. Cắt bỏ cây con thành nút lá nếu alpha_eff <= self.ccp_alpha.
        raise NotImplementedError("Hãy tự cài đặt hàm _prune_cost_complexity tại đây")

    # Huấn luyện cây CART nhị phân và áp dụng tỉa cành nếu ccp_alpha > 0.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Xây dựng cây nhị phân đệ quy bằng _best_split.
        # 2. Nếu self.ccp_alpha > 0: gọi _prune_cost_complexity để giảm phương sai.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán nhãn (hoặc giá trị trung bình nút lá) cho tập dữ liệu X.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Duyệt từng mẫu qua các nút nhị phân (x[j] <= threshold) tới nút lá.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    print(ID3DecisionTree(), C45DecisionTree(), CARTDecisionTree())
