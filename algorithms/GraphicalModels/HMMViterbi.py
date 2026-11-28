import numpy as np

# Thuật toán quy hoạch động Viterbi giải mã chuỗi trạng thái ẩn tối ưu (Best Hidden State Sequence).
class HMMViterbi:
    # Khởi tạo ma trận chuyển trạng thái A, ma trận phát xạ B và vector xác suất ban đầu pi.
    def __init__(self, A, B, pi):
        self.A = A
        self.B = B
        self.pi = pi

    # Tìm đường đi trạng thái ẩn tối ưu thỏa mãn xác suất cực đại.
    def decode(self, observations):
        # Hướng dẫn:
        # 1. Khởi tạo viterbi[0, i] = log(pi[i]) + log(B[i, obs[0]]), backpointer[0, i] = 0.
        # 2. Quy nạp t từ 1 đến T-1:
        #    viterbi[t, j] = max_i (viterbi[t-1, i] + log(A[i, j])) + log(B[j, obs[t]]).
        #    backpointer[t, j] = argmax_i (viterbi[t-1, i] + log(A[i, j])).
        # 3. Truy vết ngược từ trạng thái kết thúc có log-prob lớn nhất.
        # 4. Trả về danh sách chuỗi trạng thái ẩn tối ưu.
        raise NotImplementedError("Hãy tự cài đặt hàm decode tại đây")


if __name__ == "__main__":
    viterbi = HMMViterbi(np.eye(2), np.eye(2), np.array([0.5, 0.5]))
    print('HMMViterbi initialized successfully.')
