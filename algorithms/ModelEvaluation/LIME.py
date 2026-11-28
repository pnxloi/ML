import numpy as np

# Giải thích dự đoán cục bộ của mô hình hộp đen bằng mô hình xấp xỉ tuyến tính cục bộ (Local Interpretable Model-agnostic Explanations).
class LIME:
    # Khởi tạo hàm dự đoán của mô hình hộp đen, số mẫu nhiễu sinh quanh lân cận và độ rộng hàm nhân kernel.
    def __init__(self, predict_func=None, n_samples=1000, kernel_width=None):
        self.predict_func = predict_func
        self.n_samples = n_samples
        self.kernel_width = kernel_width

    # Tạo các mẫu lân cận có nhiễu, đánh giá mô hình hộp đen và khớp mô hình tuyến tính đơn giản có trọng số.
    def explain_instance(self, x_instance):
        # Hướng dẫn:
        # 1. Sinh n_samples điểm lân cận x_prime bằng cách thêm nhiễu Gauss quanh x_instance.
        # 2. Dự đoán đầu ra y_prime cho các điểm lân cận bằng predict_func.
        # 3. Tính khoảng cách và gán trọng số khoảng cách mũ: w = exp(-d(x, x')^2 / kernel_width^2).
        # 4. Huấn luyện mô hình hồi quy tuyến tính có điều chuẩn (ví dụ Ridge hoặc Lasso) trên (x_prime, y_prime) với trọng số w.
        # 5. Trích xuất các hệ số hồi quy làm trọng số giải thích mức độ đóng góp của từng đặc trưng.
        raise NotImplementedError("Hãy tự cài đặt hàm explain_instance tại đây")


if __name__ == "__main__":
    lime = LIME()
    print('LIME initialized successfully.')
