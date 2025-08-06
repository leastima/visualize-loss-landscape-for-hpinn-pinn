import numpy as np
import deepxde as dde


"""
近似 delta 函数。
参数:
x : np.ndarray
输入数组，形状为 (n, 2)，表示 n 个点的坐标。

返回值:
np.ndarray
与输入形状相同的数组，值为正态分布的结果。
"""
def J(x):
    # Approximate the delta function
    y = x[:, 1:] + 1.5
    # hat function of width 2 * h
    # h = 0.5
    # return 1 / h * np.maximum(1 - np.abs(y / h), 0)
    # normal distribution of width ~2 * 2.5h
    h = 0.2
    return 1 / (h * np.pi ** 0.5) * np.exp(-((y / h) ** 2)) * (np.abs(y) < 0.5)
    # constant function of width 2 * h
    # h = 0.25
    # return 1 / (2 * h) * (np.abs(y) < h)


"""
生成一个目标函数，表示正方形区域的特征。

参数:
X : np.ndarray
    输入数组，形状为 (n, 2)，表示 n 个点的坐标。

返回值:
np.ndarray
    数组，表示每个点是否在目标正方形区域内，1 表示在内，0 表示在外。
"""
def target_square(X):
    f1 = np.heaviside((X[:, :1] + 0.5) * (0.5 - X[:, :1]), 0.5)
    f2 = np.heaviside((X[:, 1:] - 1) * (2 - X[:, 1:]), 0.5)
    return f1 * f2


"""
生成一个目标函数，表示环形区域的特征。

参数:
X : np.ndarray
    输入数组，形状为 (n, 2)，表示 n 个点的坐标。

返回值:
np.ndarray
    数组，表示每个点是否在环形区域内，1 表示在内，0 表示在外。
"""
def target_ring(X):
    d = np.linalg.norm(X - np.array([0, 1.5]), axis=1, keepdims=True)
    return np.heaviside((d - 0.9) * (1 - d), 0.5)


"""
生成一个目标函数，表示脸部特征的形状，包括眼睛和嘴巴。

参数:
X : np.ndarray
    输入数组，形状为 (n, 2)，表示 n 个点的坐标。

返回值:
np.ndarray
    数组，表示每个点是否在脸部特征内部，1 表示在内，0 表示在外。
"""
def target_face(X):
    c = dde.geometry.Disk([0, 1.5], 1) - dde.geometry.Disk([0, 1.5], 0.9)
    eye1 = dde.geometry.Disk([-0.5, 1.8], 0.1)
    eye2 = dde.geometry.Disk([0.5, 1.8], 0.1)
    mouth = dde.geometry.Disk([0, 1.3], 0.4) & dde.geometry.Rectangle(
        [-0.4, 0], [0.4, 1.3]
    )
    face = c | eye1 | eye2 | mouth
    return np.array([int(face.inside(x)) for x in X])[:, None]


"""
根据给定的索引和部分（实部或虚部）返回对应的索引。

参数:
i : int
    电场分量的索引（1、2或3）。
part : str
    要返回的部分，"Re" 表示实部，"Im" 表示虚部。

返回值:
int
    对应的索引。
"""
def getEcomp(i, part):
    if part not in ["Re", "Im"]:
        raise ValueError(f"part={part}")
    # if i == 1:
    #     idx = 0 if part == "Re" else 1
    # elif i == 2:
    #     idx = 2 if part == "Re" else 3
    # elif i == 3:
    #     idx = 4 if part == "Re" else 5
    idx = 0 if part == "Re" else 1
    return idx


"""
从输出中提取特定的电场分量。

参数:
outputs : np.ndarray
    包含电场分量的数组，形状为 (n, m)。
i : int
    电场分量的索引（1、2或3）。
part : str
    要提取的部分，"Re" 表示实部，"Im" 表示虚部。

返回值:
np.ndarray
    包含指定电场分量的值。
"""
def getE(outputs, i, part):
    idx = getEcomp(i, part)
    return outputs[:, idx : idx + 1]


# 定义一个二维数组，表示计算域的边界框（BOX）。
# BOX = [[-2, -2], [2, 3]] 表示左下角 (-2, -2) 和右上角 (2, 3) 的坐标。
BOX = np.array([[-2, -2], [2, 3]])

# 设置一个常量，表示吸收边界条件的深度（DPML）。
DPML = 1

# 定义一个常量，表示频率的角频率（OMEGA）。
# OMEGA = 2 * pi 表示一个周期性的信号的频率。
OMEGA = 2 * np.pi

# 计算一个常量 SIGMA0，通常用于表示某种衰减系数。
# 这个值的计算涉及一个小的数值（1e-20），并根据 DPML 的值进行归一化。
SIGMA0 = -np.log(1e-20) / (4 * DPML ** 3 / 3)

# 设置目标函数为 target_square，表示计算过程中使用的目标区域为正方形。
target = target_square

dx = 0.05