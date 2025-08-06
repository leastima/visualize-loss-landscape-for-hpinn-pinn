import deepxde as dde
from scipy.interpolate import griddata

from hpinn_bc import *
from hpinn_pde import *

net = dde.maps.PFNN([2] + [[48] * 3] * 4 + [3], "tanh", "Glorot normal")
net.apply_feature_transform(feature_transform)
net.apply_output_transform(output_transform)

def l2_relative_error_1(y_true, y_pred):
    return dde.metrics.nanl2_relative_error(y_true[:, 0], y_pred[:, 0])


def l2_relative_error_2(y_true, y_pred):
    return dde.metrics.nanl2_relative_error(y_true[:, 1], y_pred[:, 1])

def evaluate_model(model, test_x, test_y):
    # 预测
    predictions = model.predict(test_x)

    # 计算评估指标
    error1 = l2_relative_error_1(test_y, predictions)
    error2 = l2_relative_error_2(test_y, predictions)

    print(f"L2 Relative Error 1: {error1}")
    print(f"L2 Relative Error 2: {error2}")

def solution_forward(x):
    # solution for normal distribution J
    d = np.loadtxt("FDTD.dat")
    ReE = griddata(d[:, :2], d[:, 2], x)
    ImE = griddata(d[:, :2], d[:, 3], x)
    return np.vstack((ReE, ImE)).T

def auxiliary_var_function(train_x):
    """
    计算辅助变量，基于输入的训练数据 train_x。

    参数:
    train_x : np.ndarray
        输入数据的数组，形状为 (N, D)，其中 N 是样本数量，D 是维度。

    返回值:
    aux_vars : np.ndarray
        计算得到的辅助变量，形状为 (N, M)，其中 M 是辅助变量的数量。
    """
    # 假设我们需要生成一些与输入相关的辅助变量
    # 这里示范生成一些简单的辅助变量，例如 x 和 y 的平方和
    x = train_x[:, 0]
    y = train_x[:, 1]

    # 计算辅助变量
    # aux_var1 = x ** 2 + y ** 2  # 示例：平方和
    # aux_var2 = np.sin(x) * np.cos(y)  # 示例：正弦和余弦组合

    # 将辅助变量合并成一个数组
    aux_vars = np.column_stack((x, y))

    # print('aux_vars :')
    # print(aux_vars)

    return aux_vars

losses = [
    dde.OperatorBC(geom, target_bc, lambda x, _: geom3_small.inside(x)),
    # dde.OperatorBC(geom, target1, lambda x, _: geom3_in.inside(x)),
    # dde.OperatorBC(geom, target0, lambda x, _: geom3_out.inside(x)),
]

data = dde.data.PDE(
    geom,
    pde_domain,
    # None,
    losses,
    # [],
    num_domain=int(geom.area / dx ** 2),
    num_boundary=int(geom.perimeter / dx),
    # anchors=anchors,
    # num_test=50000,
    # solution=solution_forward,
    auxiliary_var_function=auxiliary_var_function
)

print("Input shape:", data.train_x.shape)
model = dde.Model(data, net)
print(model)

# loss_weights = [0.5] * 2
mu = 2
print("-" * 80)
print(f"Iteration 0: mu = {mu}\n")
# loss_weights = [0.5 * mu] * 2 + [1]  # penalty
loss_weights = [0.5 * mu] * 2 + [0, 0] + [1]  # augmented_Lagrangian
model.compile(
    "adam",
    lr=0.001,
    loss_weights=loss_weights,
    # metrics=[l2_relative_error_1, l2_relative_error_2],
)
losshistory, train_state = model.train(epochs=500)
# 检查 y_test 和 y_pred_test 的值
print("y_test:", train_state.y_test)
print("y_pred_test:", train_state.y_pred_test)
# save_epsilon(geom2, model, "epsilon_init.dat")
# return
# model.compile(
#     "L-BFGS-B",
#     loss_weights=loss_weights,
#     # metrics=[l2_relative_error_1, l2_relative_error_2],
# )
# losshistory, train_state = model.train()
print(losshistory)
print(train_state)
dde.saveplot(losshistory, train_state, issave=True, isplot=True)



# # 评估模型
# test_x = geom.uniform_points(10000)  # 生成 10000 个测试点
# test_y = solution_forward(test_x)  # 计算真实标签
#
# # 评估模型
# evaluate_model(model, test_x, test_y)
