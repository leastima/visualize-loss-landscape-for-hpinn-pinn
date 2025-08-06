import deepxde as dde
import numpy as np
from hpinn_config import *
from hpinn_bc import *

geom = dde.geometry.Rectangle(BOX[0] - DPML, BOX[1] + DPML)
geom1 = dde.geometry.Rectangle(BOX[0] - DPML, [BOX[1][0] + DPML, -1])
geom2 = dde.geometry.Rectangle([BOX[0][0] - DPML, -1], [BOX[1][0] + DPML, 0])
geom3 = dde.geometry.Rectangle([BOX[0][0] - DPML, 0], BOX[1] + DPML)
geom3_small = dde.geometry.Rectangle([BOX[0][0], 0], BOX[1])


"""
计算吸收边界条件的 sigma 值及其导数。

参数:
X : np.ndarray
    输入数组，形状为 (n, 2)，表示 n 个点的坐标。

返回值:
A1, B1, A2, B2, A3, B3, A4, B4 : np.ndarray
    各个方向的计算结果，用于后续 PDE 求解。
"""
def PML(X):
    def sigma(x, a, b):
        """sigma(x) = 0 if a < x < b, else grows cubically from zero.
        """

        def _sigma(d):
            return SIGMA0 * d ** 2 * np.heaviside(d, 0)

        return _sigma(a - x) + _sigma(x - b)

    def dsigma(x, a, b):
        def _sigma(d):
            return 2 * SIGMA0 * d * np.heaviside(d, 0)

        return -_sigma(a - x) + _sigma(x - b)

    sigma_x = sigma(X[:, :1], BOX[0][0], BOX[1][0])
    AB1 = 1 / (1 + 1j / OMEGA * sigma_x) ** 2
    A1, B1 = AB1.real, AB1.imag

    dsigma_x = dsigma(X[:, :1], BOX[0][0], BOX[1][0])
    AB2 = -1j / OMEGA * dsigma_x * AB1 / (1 + 1j / OMEGA * sigma_x)
    A2, B2 = AB2.real, AB2.imag

    sigma_y = sigma(X[:, 1:], BOX[0][1], BOX[1][1])
    AB3 = 1 / (1 + 1j / OMEGA * sigma_y) ** 2
    A3, B3 = AB3.real, AB3.imag

    dsigma_y = dsigma(X[:, 1:], BOX[0][1], BOX[1][1])
    AB4 = -1j / OMEGA * dsigma_y * AB3 / (1 + 1j / OMEGA * sigma_y)
    A4, B4 = AB4.real, AB4.imag
    return A1, B1, A2, B2, A3, B3, A4, B4


"""
定义偏微分方程 (PDE) 的损失函数。

参数:
inputs : np.ndarray
    输入数据的数组。
outputs : np.ndarray
    模型输出的数组。
X : np.ndarray
    输入点的坐标。
ReE : int
    实部的索引。
ImE : int
    虚部的索引。
eps : float
    正则化参数。
    
E=ReE+i⋅ImE

返回值:
loss_Re, loss_Im : np.ndarray
    实部和虚部的损失。
"""
def pde(inputs, outputs, X, ReE, ImE, eps):
    # 调用 PML 函数计算各个方向的 A 和 B 值。
    A1, B1, A2, B2, A3, B3, A4, B4 = PML(X)

    # 计算实部 E 的 x 和 y 方向的一阶导数。
    dReE_x = dde.grad.jacobian(outputs, inputs, i=ReE, j=0)
    dReE_y = dde.grad.jacobian(outputs, inputs, i=ReE, j=1)

    # 计算实部 E 的 x 和 y 方向的二阶导数。
    dReE_xx = dde.grad.hessian(outputs, inputs, component=ReE, i=0, j=0)
    dReE_yy = dde.grad.hessian(outputs, inputs, component=ReE, i=1, j=1)

    # 计算虚部 E 的 x 和 y 方向的一阶导数。
    dImE_x = dde.grad.jacobian(outputs, inputs, i=ImE, j=0)
    dImE_y = dde.grad.jacobian(outputs, inputs, i=ImE, j=1)

    # 计算虚部 E 的 x 和 y 方向的二阶导数。
    dImE_xx = dde.grad.hessian(outputs, inputs, component=ImE, i=0, j=0)
    dImE_yy = dde.grad.hessian(outputs, inputs, component=ImE, i=1, j=1)

    # 提取实部和虚部的输出。
    ReE = outputs[:, ReE: ReE + 1]
    ImE = outputs[:, ImE: ImE + 1]

    # 计算实部的损失。
    loss_Re = (
            (A1 * dReE_xx + A2 * dReE_x + A3 * dReE_yy + A4 * dReE_y) / OMEGA
            - (B1 * dImE_xx + B2 * dImE_x + B3 * dImE_yy + B4 * dImE_y) / OMEGA
            + eps * OMEGA * ReE
    )

    # 计算虚部的损失。
    loss_Im = (
            (A1 * dImE_xx + A2 * dImE_x + A3 * dImE_yy + A4 * dImE_y) / OMEGA
            + (B1 * dReE_xx + B2 * dReE_x + B3 * dReE_yy + B4 * dReE_y) / OMEGA
            + eps * OMEGA * ImE
            + J(X)  # 额外的损失项，可能与源项有关
    )

    # 返回实部和虚部的损失，可能用于增强拉格朗日法。
    return loss_Re, loss_Im, loss_Re, loss_Im  # augmented_Lagrangian


"""
计算偏微分方程 (PDE) 的损失，并动态调整 eps 值。

参数:
inputs : np.ndarray
    输入数据，通常是用于计算的坐标或变量。
outputs : np.ndarray
    模型的输出，包含计算结果。
X : np.ndarray
    表示坐标的数组，形状为 (n, 2)，表示 n 个点的 (x, y) 坐标。

返回值:
np.ndarray
    计算得到的 PDE 损失。
"""
def pde_domain(inputs, outputs, X):
    # 计算条件：判断 y 坐标是否在 (-1, 0) 范围内
    condition = np.logical_and(X[:, 1:] < 0, X[:, 1:] > -1)

    # 根据条件动态调整 eps 值
    # 在条件满足时，eps 取 outputs 的最后一列值；不满足时，eps 设为 1
    eps = outputs[:, -1:] * condition + 1 - condition

    # 调用 pde 函数，计算 PDE 的损失并返回
    return pde(inputs, outputs, X, 0, 1, eps)


"""
计算目标边界条件的损失，评估输出与期望目标之间的差异。

参数:
inputs : np.ndarray
    输入数据，可能用于边界条件计算。
outputs : np.ndarray
    模型的输出，包含计算结果。
X : np.ndarray
    表示坐标的数组，形状为 (n, 2)，表示 n 个点的 (x, y) 坐标。

返回值:
np.ndarray
    目标边界条件的损失。
"""
# def target_bc(inputs, outputs, X):
#     # 计算电场强度的平方和，并减去目标值
#     # 获取输出中第 3 列的实部和虚部，并计算它们的平方和
#     return getE(outputs, 3, "Re") ** 2 + getE(outputs, 3, "Im") ** 2 - target(X)
def target_bc(inputs, outputs, X):
    # 计算电场强度的平方和，并减去目标值
    # 获取输出中第 3 列的实部和虚部，并计算它们的平方和
    ReE = getE(outputs.detach(), 3, "Re")  # 使用 detach()
    ImE = getE(outputs.detach(), 3, "Im")  # 使用 detach()

    # 将 X 转换为 NumPy 数组（如果 X 是 Tensor）
    if isinstance(X, torch.Tensor):
        X = X.detach().numpy()

    return ReE ** 2 + ImE ** 2 - target(X)

"""
添加边界条件到损失列表。

参数:
type : str
    边界类型
losses : list
    存储边界条件的损失列表。
geom : Geometry
    边界条件所使用的几何实例。
target_bc : function
    边界条件函数，接受输入、输出和坐标，返回损失。
condition_func : function
    一个函数，接受坐标 x 和几何实例，返回一个布尔值，指示点是否在指定区域内。

可支持的边界:
DirichletBC:
描述：指定边界处的函数值。
示例：DirichletBC(geom, func, on_boundary)
NeumannBC:
描述：指定边界处的法向导数值。
示例：NeumannBC(geom, func, on_boundary)
RobinBC:
描述：混合边界条件，结合了 Dirichlet 和 Neumann 条件。
示例：RobinBC(geom, func, on_boundary)
PeriodicBC:
描述：周期性边界条件，将两个边界的输出相等。
示例：PeriodicBC(geom, component_x, on_boundary)
OperatorBC:
描述：一般算子边界条件，使用自定义函数进行比较。
示例：OperatorBC(geom, func, on_boundary)
PointSetBC:
描述：在特定点集上施加 Dirichlet 边界条件。
示例：PointSetBC(points, values, component)
PointSetOperatorBC:
描述：在特定点集上施加一般算子边界条件。
示例：PointSetOperatorBC(points, values, func)
Interface2DBC:
描述：在 2D 接口上施加边界条件。
示例：Interface2DBC(geom, func, on_boundary1, on_boundary2, direction)
"""
def add_boundary_condition(bc_type, eqa_type, geom, target_bc=None):
    losses = []
    if bc_type == 'OperatorBC':
        # 创建 OperatorBC 实例并添加到损失列表
        losses += [
            dde.OperatorBC(geom, target_bc, lambda x, _: geom3_small.inside(x))
        ]
    elif bc_type == 'PeriodicBC':
        if eqa_type == 'convection':
            losses += [
                dde.PeriodicBC(geom, 0, on_boundary=on_convection_boundary, component=0)
            ]
        else:
            losses += [
                dde.PeriodicBC(geom, 0, boundary1_leftright, derivative_order=0, component=0),
                dde.PeriodicBC(geom, 0, boundary1_leftright, derivative_order=1, component=0),
                dde.PeriodicBC(geom, 0, boundary1_leftright, derivative_order=0, component=1),
                dde.PeriodicBC(geom, 0, boundary1_leftright, derivative_order=1, component=1),
                dde.PeriodicBC(geom, 0, boundary2, derivative_order=0, component=2),
                dde.PeriodicBC(geom, 0, boundary2, derivative_order=1, component=2),
                dde.PeriodicBC(geom, 0, boundary2, derivative_order=0, component=3),
                dde.PeriodicBC(geom, 0, boundary2, derivative_order=1, component=3),
                dde.PeriodicBC(geom, 0, boundary3_leftright, derivative_order=0, component=4),
                dde.PeriodicBC(geom, 0, boundary3_leftright, derivative_order=1, component=4),
                dde.PeriodicBC(geom, 0, boundary3_leftright, derivative_order=0, component=5),
                dde.PeriodicBC(geom, 0, boundary3_leftright, derivative_order=1, component=5),
            ]

    return losses


"""
创建 PDE 数据实例。

参数:
geom : Geometry
    定义计算域的几何实例。
pde_domain : function
    用于定义 PDE 的函数。
losses : list
    边界条件的损失列表。
dx : float, optional
    网格大小，默认值为 0.05。
num_test : int, optional
    测试点的数量，默认为 50000。

返回值:
dde.data.PDE
    创建的 PDE 数据实例。
"""
def create_pde_data(geom, pde_domain, losses, dx=0.05, num_test=50000):
    # 计算域内和边界上的点数
    num_domain = int(geom.area / dx ** 2)
    num_boundary = int(geom.perimeter / dx)

    # 创建并返回 PDE 数据实例
    return dde.data.PDE(
        geometry=geom,
        pde=pde_domain,
        bcs=losses,
        num_domain=num_domain,
        num_boundary=num_boundary,
        # anchors=anchors,  # 可选参数
        # num_test=num_test,  # 可选参数
        # solution=solution_forward  # 可选参数
    )



"""
创建 TimePDE 数据实例。

参数:
geom : Geometry
    定义计算域的几何实例。
time_pde : function
    用于定义时间依赖 PDE 的函数。
losses : list
    边界条件的损失列表。
dx : float, optional
    网格大小，默认值为 0.05。
num_test : int, optional
    测试点的数量，默认为 50000。

返回值:
dde.data.TimePDE
    创建的 TimePDE 数据实例。
"""
def create_timepde_data(geom, time_pde, losses, dx=0.05, num_test=50000):
    # 计算域内和边界上的点数
    num_domain = int(geom.area / dx ** 2)
    num_boundary = int(geom.perimeter / dx)

    # 创建并返回 TimePDE 数据实例
    return dde.data.TimePDE(
        geometryxtime=geom,
        pde=time_pde,
        ic_bcs=losses,
        num_domain=num_domain,
        num_boundary=num_boundary,
        # num_test=num_test,  # 可选参数
        # solution=solution_forward  # 可选参数
    )


# losses = add_boundary_condition('OperatorBC', geom, target_bc)
# data = create_pde_data(geom, pde_domain, losses)


"""
定义对流方程的 PDE: du/dx + beta * du/dt = 0

参数:
beta : float
    对流速度系数。

返回值:
function
    用于 DeepXDE 的 PDE 函数。
"""
def convection_pde(beta):
    def pde(x, u):
        du_dx = dde.grad.jacobian(u, x, i=0, j=0)  # du/dx
        du_dt = dde.grad.jacobian(u, x, i=0, j=1)   # du/dt
        return du_dx + beta * du_dt

    return pde

"""
创建对流方程的 PDE 数据实例。

参数:
beta : float
    对流速度系数。
dx : float, optional
    网格大小，默认值为 0.05。
num_test : int, optional
    测试点的数量，默认为 50000。

返回值:
dde.data.PDE
    创建的 PDE 数据实例。
"""
def create_convection_data(beta, dx=0.05, bc_losses=[], num_test=50000):
    # 定义计算域
    geom = dde.geometry.Rectangle(xmin=[0, 0], xmax=[2 * np.pi, 1])

    # 创建 PDE
    pde = convection_pde(beta)

    # 计算域内和边界上的点数
    num_domain = int(geom.area / dx ** 2)
    num_boundary = int(geom.perimeter / dx)

    # 创建并返回 PDE 数据实例
    return dde.data.PDE(
        geometry=geom,
        pde=pde,
        bcs=bc_losses,  # 可以根据需要添加边界条件
        num_domain=num_domain,
        num_boundary=num_boundary,
        # num_test=num_test,
    )


################
# origin
################
losses = add_boundary_condition('OperatorBC', None, geom)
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
)
print(data)


################
# convection
################

# beta_value = 1.0
# beta = dde.Variable(beta_value)
#
# geom_space = dde.geometry.Interval(0, 2*np.pi)
# timedomain = dde.geometry.TimeDomain(0, 1)
# geomtime = dde.geometry.GeometryXTime(geom_space, timedomain)
#
# # 初始条件
# def fun_init(x):
#     return np.sin(x[0])  # x[0] 是空间维度
#
# # 周期性边界条件
# def periodic_boundary(x, on_boundary):
#     return np.isclose(x[0], 0) or np.isclose(x[0], 2 * np.pi)
#
# # 创建初始条件
# ic = dde.icbc.IC(geomtime, fun_init, lambda _, on_initial: on_initial)
#
# # 创建周期性边界条件
# bc = dde.icbc.PeriodicBC(
#     geom_space,             # 定义的几何体
#     component_x=0,         # 应用于第一个变量 (u)
#     on_boundary=on_convection_boundary,  # 边界条件
#     derivative_order=0      # 一阶导数，如果需要可以改为1
# )
#
# data = dde.data.TimePDE(
#     geomtime,
#     convection_pde(beta),
#     [ic, bc],
#     num_domain=2000,
#     num_boundary=100,
#     num_initial=100,
# )
#
# print(data)