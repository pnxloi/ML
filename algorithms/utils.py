import numpy as np


# Tính hàm Sigmoid ổn định số học cho mọi giá trị thực.
def sigmoid(z):
    z = np.asarray(z, dtype=float)
    pos = z >= 0
    out = np.empty_like(z, dtype=float)
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


# Tính hàm Softmax ổn định số học theo trục cuối cùng.
def softmax(z, axis=-1):
    z = np.asarray(z, dtype=float)
    shifted = z - np.max(z, axis=axis, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=axis, keepdims=True)


# Tính log(sum(exp(a))) ổn định số học tránh tràn và triệt tiêu.
def log_sum_exp(a, axis=-1, keepdims=False):
    a = np.asarray(a, dtype=float)
    m = np.max(a, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return res if keepdims else np.squeeze(res, axis=axis)


# Tính ma trận bình phương khoảng cách Euclidean đôi một giữa X và Y.
def pairwise_sq_dists(X, Y=None):
    X = np.asarray(X, dtype=float)
    Y = X if Y is None else np.asarray(Y, dtype=float)
    sq = (
        np.sum(X ** 2, axis=1, keepdims=True)
        + np.sum(Y ** 2, axis=1)
        - 2.0 * (X @ Y.T)
    )
    return np.maximum(sq, 0.0)


# Tính ma trận khoảng cách Euclidean đôi một giữa X và Y.
def pairwise_dists(X, Y=None):
    return np.sqrt(pairwise_sq_dists(X, Y))


# Ghép thêm cột hằng số 1 vào đầu ma trận đặc trưng để biểu diễn hệ số chặn.
def add_bias(X):
    X = np.asarray(X, dtype=float)
    return np.hstack([np.ones((X.shape[0], 1)), X])


# Chuyển vector chỉ số lớp thành ma trận mã hóa one-hot.
def one_hot(y, n_classes=None):
    y = np.asarray(y, dtype=int).ravel()
    k = int(np.max(y)) + 1 if n_classes is None else n_classes
    out = np.zeros((y.shape[0], k), dtype=float)
    out[np.arange(y.shape[0]), y] = 1.0
    return out
