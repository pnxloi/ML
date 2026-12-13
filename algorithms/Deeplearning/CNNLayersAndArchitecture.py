import numpy as np


# Lớp đệm biên Padding 2D hỗ trợ Zero Padding và Constant Padding cho tensor ảnh (N, C, H, W).
class PaddingLayer:
    # Khởi tạo kích thước đệm pad và hằng số đệm constant_value (0.0 là Zero Padding).
    def __init__(self, pad=1, constant_value=0.0):
        self.pad = pad
        self.constant_value = constant_value

    # Đệm biên chiều không gian (H, W) của tensor 4D (N, C, H, W).
    def forward(self, X):
        # Hướng dẫn:
        # 1. Dùng np.pad(X, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode='constant', constant_values=constant_value).
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Cắt bỏ viền đệm để truyền ngược gradient về đúng kích thước đầu vào ban đầu.
    def backward(self, dOut):
        # Hướng dẫn:
        # 1. Nếu pad == 0 trả về dOut; ngược lại trả về dOut[:, :, pad:-pad, pad:-pad].
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


# Lớp tích chập 2D (Cross-Correlation) tối ưu hóa bằng kỹ thuật im2col / col2im.
class Conv2DLayer:
    # Khởi tạo số kênh vào/ra, kích thước bộ lọc kernel_size, bước trượt stride và đệm padding.
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.W = None
        self.b = None
        self.cache_ = None

    # Thực hiện tích chập 2D bằng phép nhân ma trận sau biến đổi im2col cho tensor (N, C_in, H, W).
    def forward(self, X):
        # Hướng dẫn:
        # 1. Tính H_out = (H + 2*pad - K) // stride + 1 và W_out tương tự.
        # 2. Trải phẳng các cửa sổ trượt thành ma trận X_col rồi nhân với W_reshaped + b và định dạng (N, C_out, H_out, W_out).
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Lan truyền ngược tính dW, db và tái tạo dX bằng thao tác col2im.
    def backward(self, dOut):
        # Hướng dẫn:
        # 1. Tính dW từ dOut_reshaped @ X_col.T và db = sum(dOut, axis=(0, 2, 3)).
        # 2. Tính dX_col = W_reshaped.T @ dOut_reshaped rồi gom ngược bằng col2im để trả về dX.
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


# Lớp Max Pooling 2D giảm độ phân giải không gian và định tuyến gradient qua vị trí argmax.
class MaxPooling2DLayer:
    # Khởi tạo kích thước cửa sổ pool_size và bước trượt stride.
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size
        self.stride = stride
        self.cache_ = None

    # Lấy giá trị cực đại trên mỗi cửa sổ (pool_size x pool_size) và lưu mặt nạ vị trí cực đại.
    def forward(self, X):
        # Hướng dẫn:
        # 1. Duyệt hoặc reshape các cửa sổ trượt lấy np.max và lưu chỉ số argmax vào self.cache_.
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Chỉ truyền gradient dOut ngược về đúng vị trí đạt cực đại ở lượt forward.
    def backward(self, dOut):
        # Hướng dẫn:
        # 1. Khởi tạo dX toàn 0 cùng shape đầu vào và cộng dồn dOut vào các tọa độ argmax đã lưu.
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


# Lớp Average Pooling 2D tính trung bình cục bộ và phân bổ đều gradient khi lan truyền ngược.
class AvgPooling2DLayer:
    # Khởi tạo kích thước cửa sổ pool_size và bước trượt stride.
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size
        self.stride = stride
        self.input_shape_ = None

    # Tính trung bình trên mỗi cửa sổ không gian (pool_size x pool_size).
    def forward(self, X):
        # Hướng dẫn:
        # 1. Lưu self.input_shape_ = X.shape và tính np.mean trên từng vùng cửa sổ.
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Chia đều gradient dOut cho (pool_size * pool_size) trên từng cửa sổ đầu vào.
    def backward(self, dOut):
        # Hướng dẫn:
        # 1. Phân phối dOut / (pool_size ** 2) vào từng cửa sổ tương ứng của dX.
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


# Lớp phóng đại không gian UpSampling 2D (Nearest-Neighbor) cho kiến trúc giải mã / phân đoạn.
class UpSampling2DLayer:
    # Khởi tạo hệ số phóng đại nguyên scale_factor.
    def __init__(self, scale_factor=2):
        self.scale_factor = scale_factor

    # Nhân bản pixel theo hệ số scale_factor trên hai chiều H và W bằng np.repeat.
    def forward(self, X):
        # Hướng dẫn:
        # 1. Trả về np.repeat(np.repeat(X, scale_factor, axis=2), scale_factor, axis=3).
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Cộng gộp gradient của từng khối (scale_factor x scale_factor) về 1 pixel đầu vào.
    def backward(self, dOut):
        # Hướng dẫn:
        # 1. Reshape dOut thành (N, C, H, s, W, s) rồi cộng trên hai trục (3, 5).
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


# Lớp biến đổi hình dạng tensor (Flatten từ 4D sang 2D hoặc Reshape theo shape đích).
class FlattenReshapeLayer:
    # Khởi tạo hình dạng đích target_shape (None tương ứng thao tác Flatten giữ nguyên chiều batch N).
    def __init__(self, target_shape=None):
        self.target_shape = target_shape
        self.orig_shape_ = None

    # Thay đổi hình dạng tensor đầu vào và lưu hình dạng ban đầu cho backward.
    def forward(self, X):
        # Hướng dẫn:
        # 1. Lưu self.orig_shape_ = X.shape.
        # 2. Nếu target_shape is None: trả về X.reshape(X.shape[0], -1); ngược lại X.reshape(target_shape).
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Khôi phục hình dạng gradient về đúng self.orig_shape_.
    def backward(self, dOut):
        # Hướng dẫn:
        # 1. Trả về dOut.reshape(self.orig_shape_).
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


# Kiến trúc Mạng Nơ-ron Tích chập (CNN) ghép chuỗi Conv2D -> Activation -> Pooling -> Flatten -> Dense.
class ConvolutionalNeuralNetwork:
    # Khởi tạo danh sách các tầng CNN tuần tự.
    def __init__(self, layers=None):
        self.layers = layers if layers is not None else []

    # Truyền xuôi tensor ảnh (N, C, H, W) qua toàn bộ kiến trúc CNN.
    def forward(self, X):
        # Hướng dẫn:
        # 1. Chạy lần lượt layer.forward qua self.layers và trả về logits đầu ra.
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Lan truyền ngược toàn bộ kiến trúc CNN từ tầng phân loại cuối về lớp tích chập đầu tiên.
    def backward(self, dLoss):
        # Hướng dẫn:
        # 1. Duyệt ngược reversed(self.layers) và truyền gradient qua từng tầng.
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


if __name__ == "__main__":
    print(PaddingLayer(), Conv2DLayer(3, 8), MaxPooling2DLayer(), AvgPooling2DLayer(), UpSampling2DLayer(), FlattenReshapeLayer(), ConvolutionalNeuralNetwork())
