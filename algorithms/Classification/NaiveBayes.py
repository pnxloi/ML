import numpy as np

# Thuật toán Naive Bayes giả định các đặc trưng tuân theo phân phối Gauss độc lập có điều kiện.
class GaussianNaiveBayes:
    # Khởi tạo bộ phân loại Gaussian Naive Bayes.
    def __init__(self):
        self.classes_ = None
        self.mean_ = {}
        self.var_ = {}
        self.priors_ = {}

    # Ước lượng kỳ vọng, phương sai và xác suất tiên nghiệm (prior) cho từng lớp.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Xác định danh sách các nhãn duy nhất (classes_).
        # 2. Với mỗi lớp c:
        #    a. Lọc các mẫu X_c thuộc lớp c.
        #    b. Tính mean_ và var_ của từng đặc trưng trong X_c.
        #    c. Tính prior P(y=c) = len(X_c) / len(X).
        # 3. Lưu lại các thống kê vào self.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán lớp có xác suất hậu nghiệm (posterior) cực đại cho từng mẫu.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Với mỗi mẫu trong X và với mỗi lớp c:
        #    Tính log posterior = log(prior_c) + sum(log P(x_i | c)), trong đó P(x_i | c) tuân theo Gaussian PDF.
        # 2. Chọn lớp c có log posterior lớn nhất làm nhãn dự đoán.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    nb = GaussianNaiveBayes()
    print('GaussianNaiveBayes initialized successfully.')
