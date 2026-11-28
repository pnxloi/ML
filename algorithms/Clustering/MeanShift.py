import numpy as np

# Thuật toán phân cụm Mean Shift di chuyển các điểm về phía cực đại mật độ xác suất.
class MeanShift:
    # Khởi tạo độ rộng cửa sổ nhân bandwidth và số bước dịch chuyển tối đa.
    def __init__(self, bandwidth=1.0, max_iters=300):
        self.bandwidth = bandwidth
        self.max_iters = max_iters
        self.cluster_centers_ = []

    # Dịch chuyển liên tục từng điểm theo vector kỳ vọng cho đến khi hội tụ tại mode của phân phối.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Với mỗi điểm x trong X:
        #    a. Lặp dịch chuyển: x_new = sum(K(x_i - x) * x_i) / sum(K(x_i - x)).
        #    b. Dừng khi mức dịch chuyển < threshold.
        # 2. Gom các điểm cực đại gần nhau (trong khoảng bandwidth / 2) thành tâm cụm duy nhất.
        # 3. Lưu các tâm cụm vào self.cluster_centers_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Gán nhãn cụm theo tâm hội tụ gần nhất.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính khoảng cách từ mỗi điểm trong X đến các tâm cụm.
        # 2. Trả về chỉ số tâm gần nhất.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    ms = MeanShift(bandwidth=0.8)
    print('MeanShift initialized successfully.')
