import numpy as np

# Thuật toán cây quyết định ID3 sử dụng Information Gain trên các thuộc tính rời rạc.
class ID3:
    # Khởi tạo độ sâu tối đa của cây ID3.
    def __init__(self, max_depth=10):
        self.max_depth = max_depth
        self.tree_ = None

    # Xây dựng cây ID3 bằng cách chọn thuộc tính có độ lợi thông tin cao nhất.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Tính entropy của tập nhãn hiện tại H(S).
        # 2. Tính Information Gain cho từng thuộc tính phân loại.
        # 3. Chọn thuộc tính có Gain lớn nhất làm nút phân nhánh.
        # 4. Đệ quy xây dựng các nhánh con cho từng giá trị của thuộc tính đã chọn.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán nhãn mẫu mới dựa trên cấu trúc cây phân nhánh rời rạc.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tra cứu giá trị thuộc tính qua từng tầng quyết định.
        # 2. Trả về nhãn tại nút lá.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    id3 = ID3()
    print('ID3 initialized successfully.')
