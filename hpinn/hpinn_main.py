import deepxde as dde
import numpy as np
import torch

from systems_pbc import *
from utils import *
from visualize import *
import argparse
import os
import time
import copy
import sys
from hessian import *
from sklearn.manifold import MDS
from collections import OrderedDict
import math
from fnn import *
from model import *

# CUDA support
if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

# 参数设置
parser = argparse.ArgumentParser()
parser.add_argument('--system', type=str, default= 'convection', help='System to study.')
parser.add_argument('--seed', type=int, default=1, help='Random initialization.')
# parser.add_argument('--collocation_seed', type=int, default=1, help='Random initialization.')
parser.add_argument('--N_f', type=int, default=5000)
parser.add_argument('--L', type=float, default=1.0, help='Multiplier on loss f.')
parser.add_argument('--lr', type=float, default=1.0)
parser.add_argument('--xgrid', type=int, default=256)
parser.add_argument('--nt', type=int, default=100)
parser.add_argument('--nu', type=float, default=0.0)
parser.add_argument('--rho', type=float, default=0.0)
parser.add_argument('--beta', type=float, default=50)
parser.add_argument('--u0_str', default='sin(x)', help='str argument for initial condition if no forcing term.')
parser.add_argument('--source', default=0, type=float, help="If there's a source term, define it here. For now, just constant force terms.")
parser.add_argument('--layers', type=str, default='50,50,50,50')
parser.add_argument('--activation', default='tanh')
parser.add_argument('--visualize', default=0, help='Visualize the solution.')
parser.add_argument('--save_model', default='hpinn_model', help='Save the model for analysis later.')
parser.add_argument('--save_path', default="hpinn_fig", help='path to save results.')
parser.add_argument('--max_seed', type=int, default=3, help='seed for group')
# parser.add_argument('--way', type=str, default="none", help='hc method')
# parser.add_argument('--way', type=str, default="Periodic_Lagrangian", help='hc method')
# parser.add_argument('--way', type=str, default="Periodic_Penalty", help='hc method')
# parser.add_argument('--way', type=str, default="Penalty", help='hc method')
# parser.add_argument('--way', type=str, default="Lagrangian", help='hc method')
parser.add_argument('--way', type=str, default="Periodic", help='hc method')
parser.add_argument('--pre', type=bool, default=1, help='use adam for pretrain')
args = parser.parse_args()

class CKA(object):
    def __init__(self):
        pass

    def centering(self, K):
        n = K.shape[0]
        unit = torch.ones([n, n])
        I = torch.eye(n)
        H = I - unit / n
        # H = H.cuda()
        return H @ K @ H

    def rbf(self, X, sigma=None):
        GX = torch.dot(X, X.T)
        KX = torch.diag(GX) - GX + (torch.diag(GX) - GX).T
        if sigma is None:
            mdist = torch.median(KX[KX != 0])
            sigma = math.sqrt(mdist)
        KX *= -0.5 / (sigma * sigma)
        KX = torch.exp(KX)
        return KX

    def kernel_HSIC(self, X, Y, sigma):
        return torch.sum(
            self.centering(self.rbf(X, sigma)) * self.centering(self.rbf(Y, sigma))
        )

    def linear_HSIC(self, X, Y):
        L_X = X @ X.T
        L_Y = Y @ Y.T
        return torch.sum(self.centering(L_X) * self.centering(L_Y))

    def linear_CKA(self, X, Y):
        hsic = self.linear_HSIC(X, Y)
        var1 = torch.sqrt(self.linear_HSIC(X, X))
        var2 = torch.sqrt(self.linear_HSIC(Y, Y))

        return hsic / (var1 * var2)

    def kernel_CKA(self, X, Y, sigma=None):
        hsic = self.kernel_HSIC(X, Y, sigma)
        var1 = torch.sqrt(self.kernel_HSIC(X, X, sigma))
        var2 = torch.sqrt(self.kernel_HSIC(Y, Y, sigma))

        return hsic / (var1 * var2)


# 定义 PDE 残差
def pde(x, u):
    u_t = dde.grad.jacobian(u, x, i=0, j=1)
    u_x = dde.grad.jacobian(u, x, i=0, j=0)

    return u_t + args.beta * u_x


# 生成数据
def gen_data():
    x = np.linspace(0, 2 * np.pi, args.xgrid, endpoint=False)
    t = np.linspace(0, 1, args.nt)
    X, T = np.meshgrid(x, t)
    X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))

    # 初始条件
    xx1 = np.hstack((X[0:1, :].T, T[0:1, :].T))
    uu1 = np.sin(xx1[:, 0:1])

    # 边界条件
    bc_lb = np.hstack((X[:, 0:1], T[:, 0:1]))
    bc_ub = np.hstack((np.full_like(T[:, 0:1], 2 * np.pi), T[:, 0:1]))

    return xx1, uu1, bc_lb, bc_ub, X_star

def penalty(model, mu, beta, max_iterations=10, last_weights = [1,1,1]):
    # 获取训练数据
    # x = model.data.train_x[np.sum(model.data.num_bcs):]
    # lambla_Re = np.zeros((len(x), 1))

    while mu < 100:
        # 更新惩罚系数
        mu *= beta
        print("-" * 80)
        # print(f"Iteration {i + 1}: mu = {mu}\n")

        # 设置损失权重
        loss_weights = [1 + mu, mu, mu]

        # 编译模型
        # model.compile("L-BFGS-B", loss_weights=loss_weights)
        model.compile("L-BFGS", loss_weights=loss_weights)

        # 训练模型
        losshistory, train_state = model.train(disregard_previous_best=True)

    return model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def augmented_Lagrangian(model, mu, beta, bc_lb, bc_ub, xx1, x1, last_weights):
    lambla_bc = np.zeros((args.nt,1))
    lambla_ic = np.zeros((args.xgrid,1))

    for i in range(1, 10):
        # lambla_Re and lambla_Im are one half smaller than that defined in the paper.
        lb = model.predict(bc_lb)
        ub = model.predict(bc_ub)
        u1 = model.predict(xx1)
        lambla_bc += (mu * abs(ub-lb))
        lambla_ic += (mu * abs(u1 - np.sin(x1)))

        mu *= beta
        print("-" * 80)
        print(f"Iteration {i}: mu = {mu}\n")

        def loss_Lagrangian_bc(x, t):
            nonlocal bc_ub, bc_lb
            bc_lb = bc_lb.to(device)
            bc_ub = bc_ub.to(device)
            n_lb = model.predict(bc_lb)
            n_ub = model.predict(bc_ub)
            y = abs(n_ub-n_lb)
            return torch.mean(torch.from_numpy(lambla_bc * y).to(device))

        def loss_Lagrangian_ic(x, t):
            nonlocal xx1
            xx1 = xx1
            n_xx = model.predict(xx1)
            y = abs(n_xx - np.sin(x1))
            return torch.mean(torch.from_numpy(lambla_ic * y).to(device))

        if len(last_weights) == 5:
            loss_weights = [1] + [0.5 * mu] * 2 + [1, 1]
            loss = ["MSE", "MSE", "MSE", loss_Lagrangian_bc, loss_Lagrangian_ic]
        else:
            loss_weights = [1] + [0.5 * mu] * 1 + [1]
            loss = ["MSE", "MSE", loss_Lagrangian_ic]
        model.compile("L-BFGS-B", loss=loss, loss_weights=loss_weights)
        losshistory, train_state = model.train(disregard_previous_best=True)
    return model

# nu = args.nu
beta = args.beta
# rho = args.rho

if args.system == 'diffusion': # just diffusion
    beta = 0.0
    rho = 0.0
elif args.system == 'convection':
    nu = 0.0
    rho = 0.0
elif args.system == 'rd': # reaction-diffusion
    beta = 0.0
elif args.system == 'reaction':
    nu = 0.0
    beta = 0.0

x = np.linspace(0, 2*np.pi, args.xgrid, endpoint=False).reshape(-1, 1) # not inclusive
t = np.linspace(0, 1, args.nt).reshape(-1, 1)
X, T = np.meshgrid(x, t) # all the X grid points T times, all the T grid points X times
X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None])) # all the x,t "test" data

# remove initial and boundaty data from X_star
t_noinitial = t[1:]
# remove boundary at x=0
x_noboundary = x[1:]
X_noboundary, T_noinitial = np.meshgrid(x_noboundary, t_noinitial)
X_star_noinitial_noboundary = np.hstack((X_noboundary.flatten()[:, None], T_noinitial.flatten()[:, None]))
print(X_star_noinitial_noboundary.shape)

# sample collocation points only from the interior (where the PDE is enforced)
set_seed(args.seed)
X_f_train = sample_random(X_star_noinitial_noboundary, args.N_f, seed=args.seed)

if 'convection' in args.system or 'diffusion' in args.system:
    u_vals = convection_diffusion(args.u0_str, nu, beta, args.source, args.xgrid, args.nt)
    G = np.full(X_f_train.shape[0], float(args.source))
elif 'rd' in args.system:
    u_vals = reaction_diffusion_discrete_solution(args.u0_str, nu, rho, args.xgrid, args.nt)
    G = np.full(X_f_train.shape[0], float(args.source))
elif 'reaction' in args.system:
    u_vals = reaction_solution(args.u0_str, rho, args.xgrid, args.nt)
    G = np.full(X_f_train.shape[0], float(args.source))
else:
    print("WARNING: System is not specified.")

u_star = u_vals.reshape(-1, 1) # Exact solution reshaped into (n, 1)
Exact = u_star.reshape(len(t), len(x)) # Exact on the (x,t) grid


# 创建几何和时间域
geom = dde.geometry.Interval(0, 2 * np.pi)
timedomain = dde.geometry.TimeDomain(0, 1)
geomtime = dde.geometry.GeometryXTime(geom, timedomain)

# 定义初始条件函数
def initial_condition(x):
    return np.sin(x[:, 0:1])  # u(0,x) = sin(x)

# 修改数据生成方式
ic_bcs = []
if args.way == "none":
    ic_bcs = [
        dde.icbc.PeriodicBC(geomtime, 0, lambda x, _: np.isclose(x[0], 0)),  # 周期性边界
        dde.icbc.IC(geomtime, initial_condition, lambda _, on_initial: on_initial),  # 初始条件
    ]
elif "Periodic" in args.way:
    ic_bcs = [
        dde.icbc.IC(geomtime, initial_condition, lambda _, on_initial: on_initial),  # 初始条件
    ]
    if "Lagrangian" in args.way:
        ic_bcs += [
            dde.icbc.IC(geomtime, initial_condition, lambda _, on_initial: on_initial),  # 初始条件
        ]
elif args.way == "Dirichlet":
    ic_bcs = [
        dde.icbc.PeriodicBC(geomtime, 0, lambda x, _: np.isclose(x[0], 0)),  # 周期性边界
    ]
elif args.way == "Penalty":
    ic_bcs = [
        dde.icbc.PeriodicBC(geomtime, 0, lambda x, _: np.isclose(x[0], 0)),  # 周期性边界
        dde.icbc.IC(geomtime, initial_condition, lambda _, on_initial: on_initial),  # 初始条件
    ]
elif args.way == "Lagrangian":
    ic_bcs = [
        dde.icbc.PeriodicBC(geomtime, 0, lambda x, _: np.isclose(x[0], 0)),  # 周期性边界
        dde.icbc.IC(geomtime, initial_condition, lambda _, on_initial: on_initial),  # 初始条件
        dde.icbc.PeriodicBC(geomtime, 0, lambda x, _: np.isclose(x[0], 0)),  # 周期性边界
        dde.icbc.IC(geomtime, initial_condition, lambda _, on_initial: on_initial),  # 初始条件
    ]
set_seed(args.seed)
data = dde.data.TimePDE(
    geomtime,
    pde,
    ic_bcs,
    num_domain=args.N_f,
    train_distribution='Hammersley',
    # train_distribution='Sobol',
    # anchors=X_f_train,
    num_initial=args.xgrid,
    num_boundary=args.nt*2
)

def feature_transform(inputs):
    # Periodic BC in x
    x, y = inputs[:, :1], inputs[:, 1:]
    return torch.cat(
        (
            torch.sin(x),
            torch.cos(x),
            # torch.cos(2 * x),
            # torch.sin(2 * x),
            # torch.cos(3 * x),
            # torch.sin(3 * x),
            # torch.cos(4 * x),
            # torch.sin(4 * x),
            # torch.cos(5 * x),
            # torch.sin(5 * x),
            # torch.cos(6 * x),
            # torch.sin(6 * x),
            y,
            # torch.cos(OMEGA * y),
            # torch.sin(OMEGA * y),
        ),
        dim=1,
    )

def output_transform(inputs, outputs):
    x, t = inputs[:, :1], inputs[:, 1:]

    # 定义初始条件
    u_initial = torch.sin(x)

    # 处理其他输出
    u = outputs[:, :1]
    # u = u * (1 - torch.exp(-t)) + u_initial * (torch.exp(-t))  # 硬约束在 t=0 时
    u = u_initial + (u - u_initial) * (1 - torch.exp(-t)) * (1 - torch.exp(t-1))  # 硬约束在 t=0 时
    # u = u_initial + u * (1 - torch.exp(-t))  # 硬约束在 t=0 时
    # u = u_initial + u * t * (1 - t)  # 硬约束在 t=0 时
    # u = u_initial + u * t  # 硬约束在 t=0 时

    # 当 t=0 时返回 u_initial，否则返回 u
    # u = torch.where(t == 0, u_initial, u)

    return torch.cat((u,), dim=1)

# 计算损失
def calculate_loss(model, system, beta, nu, rho, G=0):
    # 将数据转为 PyTorch 张量
    lmc_x_u = torch.tensor(X_u_train[:, 0:1], requires_grad=True).float().to(device)
    lmc_t_u = torch.tensor(X_u_train[:, 1:2], requires_grad=True).float().to(device)
    lmc_u = torch.tensor(u_train, requires_grad=True).float().to(device)

    lmc_x_f = torch.tensor(X_f_train[:, 0:1], requires_grad=True).float().to(device)
    lmc_t_f = torch.tensor(X_f_train[:, 1:2], requires_grad=True).float().to(device)

    # 确保优化器梯度清零
    if torch.is_grad_enabled():
        model.opt.zero_grad()

    # 计算预测值
    u_pred = model.net(torch.cat([lmc_x_u, lmc_t_u], dim=1))

    # 计算初始条件损失
    loss_u = torch.mean((lmc_u - u_pred) ** 2)

    # 计算 PDE 的残差（方程损失）
    basic_f_pred = model.net(torch.cat([lmc_x_f, lmc_t_f], dim=1))
    u_t = torch.autograd.grad(basic_f_pred, lmc_t_f, grad_outputs=torch.ones_like(basic_f_pred), retain_graph=True, create_graph=True)[0]
    u_x = torch.autograd.grad(basic_f_pred, lmc_x_f, grad_outputs=torch.ones_like(basic_f_pred), retain_graph=True, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, lmc_x_f, grad_outputs=torch.ones_like(u_x), retain_graph=True, create_graph=True)[0]

    # 根据您的 PDE 选择计算残差
    if 'convection' in system or 'diffusion' in system:
        f_pred = u_t - nu * u_xx + beta * u_x - G
    elif 'rd' in system:
        f_pred = u_t - nu * u_xx - rho * u_pred + rho * u_pred ** 2
    elif 'reaction' in system:
        f_pred = u_t - rho * u_pred + rho * u_pred ** 2
    else:
        raise ValueError("Unknown system")

    # 计算方程损失
    loss_f = torch.mean(f_pred ** 2)

    # 总损失
    # loss = loss_u + args.L * loss_f
    # print(loss_u, loss_f)
    return (loss_u, loss_f)

# for training loss
u_star = u_vals.reshape(-1, 1) # Exact solution reshaped into (n, 1)
Exact = u_star.reshape(len(t), len(x)) # Exact on the (x,t) grid

xx1 = np.hstack((X[0:1,:].T, T[0:1,:].T)) # initial condition, from x = [-end, +end] and t=0
uu1 = Exact[0:1,:].T # u(x, t) at t=0
bc_lb = np.hstack((X[:,0:1], T[:,0:1])) # boundary condition at x = 0, and t = [0, 1]
uu2 = Exact[:,0:1] # u(-end, t)

# generate the other BC, now at x=2pi
t = np.linspace(0, 1, args.nt).reshape(-1, 1)
x_bc_ub = np.array([2*np.pi]*t.shape[0]).reshape(-1, 1)
bc_ub = np.hstack((x_bc_ub, t))

u_train = uu1 # just the initial condition
X_u_train = xx1 # (x,t) for initial condition

# 构建神经网络
if "Periodic" in args.way:
    # input_num = 13
    input_num = 3
else:
    input_num = 2
layers = [input_num] + list(map(int, args.layers.split(','))) + [1]
# net = PFNN(layers, args.activation, "Glorot normal")
net = dde.nn.PFNN([input_num] + [[48] * 1] * 4 + [1], args.activation, "Glorot normal")
# net = dde.nn.FNN([input_num] + [32] * 5 + [1], args.activation, "Glorot normal")
if "Periodic" in args.way:
    net.apply_feature_transform(feature_transform)
if "Dirichlet" in args.way:
    net.apply_output_transform(output_transform)

# 定义模型
model = dde.Model(data, net)
# model = Model(data, net)

class GradientMonitor(dde.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.ic_loss = []
        self.f_loss = []
        self.sum_loss = []
    def on_epoch_end(self):
        if self.model.train_state.step % 1 == 0:
            # grads = []
            # for param in self.model.net.parameters():
            #     if param.grad is not None:
            #         grads.append(param.grad.norm().cpu().numpy())
            # print(f"当前轮次", self.model.train_state.step)
            # print(f"梯度均值：{np.mean(grads):.2e}")

            # 获取并打印训练损失和预测
            self.loss_train = self.model.train_state.loss_train  # 当前训练损失
            self.f_loss.append(self.loss_train[0] * 1e7)
            self.ic_loss.append(self.loss_train[1] * 1e7)
            self.sum_loss.append(np.sum(self.loss_train) * 1e7)
            # self.y_pred_train = self.model.train_state.y_pred_train  # 训练集预测
            # best_loss = self.loss_train
            # print(f"当前训练损失：", self.loss_train)
            # print(f"当前测试损失：", self.model.train_state.loss_test)
            # print(f"当前训练预测：")  # 打印前5个预测值

            # # 如果有测试数据，获取并打印测试损失和预测
            # if hasattr(self.model, 'test_data'):
            #     self.loss_test = self.model.test_data.loss()  # 获取测试损失
            #     self.y_pred_test = self.model.predict(self.model.test_data.X)  # 测试集预测
            #     print(f"当前测试损失：{self.loss_test:.6e}")
            #     print(f"当前测试预测：{self.y_pred_test[:5]}")  # 打印前5个预测值


# 修改训练配置
mu = 2
set_seed(args.seed)

losses = ['MSE', 'MSE', 'MSE']
loss_weights = []
if args.way == "none":
    loss_weights = [1, 1, 1]  # normal
elif args.way == "Periodic":
    loss_weights = [1, 1]
elif args.way == "Dirichlet":
    loss_weights = [1, 1]
elif args.way == "Penalty":
    loss_weights = [1, 1, 1]  # panelty
    losses = ['MSE', 'MSE', 'MSE']
elif args.way == "Lagrangian":
    loss_weights = [1] + [0.5 * mu] * 2 + [0, 0]  # augmented_Lagrangian
elif args.way == "Periodic_Penalty":
    loss_weights = [1, 1]
elif args.way == "Periodic_Lagrangian":
    loss_weights = [1] + [0.5 * mu] + [0]

training_monitor = GradientMonitor()
# model.compile("adam", lr=0.01, loss_weights=loss_weights)
if args.pre:
    model.compile("adam", lr=0.001, loss_weights=loss_weights)
bet_tmp = time.time_ns()
if args.pre:
    model.train(
            iterations=30000,
            display_every=1000,
            callbacks=[
                # EarlyStopping(patience=1000),
                # training_monitor
            ]
            )
end_tmp = time.time_ns()
first_cost = end_tmp - bet_tmp
model.compile("L-BFGS", loss_weights=loss_weights)  # 添加loss权重
# model.compile("L-BFGS-B", loss_weights=loss_weights)  # 添加loss权重
bet_tmp = time.time_ns() - first_cost
losshistory, train_state = model.train(
           # iterations=20000,
           display_every = 1000,
           # callbacks=[dde.callbacks.EarlyStopping(patience=1000)]
           # callbacks=[
           #     EarlyStopping(patience=1000),
           #     training_monitor
           #     ]
           )
end_tmp = time.time_ns()

# 转换为 NumPy 数组以便于处理
# loss_history = np.array(training_monitor.sum_loss)

# 计算每一轮次的损失和
# loss_sum = np.sum(loss_history, axis=1)

# # 创建折线图
# plt.figure(figsize=(10, 6))
#
# # 绘制每个损失函数
# # for i in range(loss_history.shape[1]):
# plt.plot(training_monitor.sum_loss, marker='o', linestyle='-', label=f'sum_loss')
# plt.plot(training_monitor.ic_loss, marker='o', linestyle='-', label=f'ic_loss')
# plt.plot(training_monitor.f_loss, marker='o', linestyle='-', label=f'f_loss')
#
# plt.xticks(ticks=range(len(training_monitor.sum_loss)), labels=range(len(training_monitor.sum_loss)))
# # 绘制损失和
# # plt.plot(loss_sum, marker='x', linestyle='--', color='r', label='Total Loss')
#
# # 添加标题和标签
# plt.title('Loss History')
# plt.xlabel('Epoch')
# plt.ylabel('Loss Value')
# plt.legend()  # 显示图例
# plt.grid()    # 添加网格

# # 显示图形
# plt.show()

if "Penalty" in args.way:
    model = penalty(model, 2, 2, last_weights=loss_weights)
elif "Lagrangian" in args.way:
    model = augmented_Lagrangian(model, 2, 2, bc_lb, bc_ub, xx1, x, last_weights=loss_weights)
if "Penalty" or "Lagrangian" in args.way:
    model.compile("L-BFGS", loss_weights=loss_weights)
    model.train(iterations=1)

# 验证结果
u_pred = model.predict(X_star)

# 计算误差（需要真实解数据）
print(train_state.loss_train)

error_u_relative = np.linalg.norm(u_star-u_pred, 2)/np.linalg.norm(u_star, 2)
error_u_abs = np.mean(np.abs(u_star - u_pred))
error_u_linf = np.linalg.norm(u_star - u_pred, np.inf)/np.linalg.norm(u_star, np.inf)

print('Error u rel: %e' % (error_u_relative))
print('Error u abs: %e' % (error_u_abs))
print('Error u linf: %e' % (error_u_linf))
print('Training loss: %e' % (np.mean(train_state.loss_train[0] + train_state.loss_train[1])))
print('F loss : %e' % (train_state.loss_train[0]))
print('U loss : %e' % (train_state.loss_train[1]))
print('Total cost : %e' % ((end_tmp - bet_tmp) / 1e9))


# 可视化等后续代码...
# dde.utils.plot_loss_history(losshistory)
# dde.utils.plot_best_state(train_state)

# visualization
if args.visualize:
    path = args.save_model
    orig_layers = args.layers

    if not os.path.exists(path):
        os.makedirs(path)

    u_pred = u_pred.reshape(len(t), len(x))
    exact_u(Exact, x, t, nu, beta, rho, orig_layers, args.N_f, args.L, args.source, args.u0_str, args.system, path=path)
    u_diff(Exact, u_pred, x, t, nu, beta, rho, args.seed, orig_layers, args.N_f, args.L, args.source, args.lr, args.u0_str, args.system, path=path)
    u_predict(u_vals, u_pred, x, t, nu, beta, rho, args.seed, orig_layers, args.N_f, args.L, args.source, args.lr, args.u0_str, args.system, path=path)

if args.save_model:
    if not os.path.exists(args.save_model):
        os.makedirs(args.save_model)
    # dde.saveplot(losshistory, train_state, issave=True, isplot=True)
    target_path = f"{args.save_model}/{args.system}_u0{args.u0_str}_nu{nu}_beta{beta}_rho{rho}_Nf{args.N_f}_{args.layers}_L{args.L}_source{args.source}_seed{args.seed}"
    save_path = model.save(target_path)
    target_path = target_path + '.pt'
    os.rename(save_path, target_path)

sys.exit(0)

loss_x_u = torch.tensor(X_u_train[:, 0:1], requires_grad=True).float().to(device)
loss_t_u = torch.tensor(X_u_train[:, 1:2], requires_grad=True).float().to(device)
u = torch.tensor(u_train, requires_grad=True).float().to(device)

loss_x_f = torch.tensor(X_f_train[:, 0:1], requires_grad=True).float().to(device)
loss_t_f = torch.tensor(X_f_train[:, 1:2], requires_grad=True).float().to(device)

loss_x_bc_lb = torch.tensor(bc_lb[:, 0:1], requires_grad=True).float().to(device)
loss_t_bc_lb = torch.tensor(bc_lb[:, 1:2], requires_grad=True).float().to(device)
loss_x_bc_ub = torch.tensor(bc_ub[:, 0:1], requires_grad=True).float().to(device)
loss_t_bc_ub = torch.tensor(bc_ub[:, 1:2], requires_grad=True).float().to(device)

if torch.is_grad_enabled():
    model.opt.zero_grad()

metrics = {}

# loss_u_pred = model.net_u(loss_x_u, loss_t_u)
# loss_u_pred_lb = model.net_u(loss_x_bc_lb, loss_t_bc_lb)
# loss_u_pred_ub = model.net_u(loss_x_bc_ub, loss_t_bc_ub)
# if nu != 0:
#     loss_u_pred_lb_x, loss_u_pred_ub_x = model.net_b_derivatives(loss_u_pred_lb, loss_u_pred_ub, loss_x_bc_lb,
#                                                                  loss_x_bc_ub)
#
# loss_f_pred = model.net_f(loss_x_f, loss_t_f)
#
# loss_u = torch.mean((u - loss_u_pred) ** 2)
# loss_b = torch.mean((loss_u_pred_lb - loss_u_pred_ub) ** 2)
# if nu != 0:
#     loss_b += torch.mean((loss_u_pred_lb_x - loss_u_pred_ub_x) ** 2)
# loss_f = torch.mean(loss_f_pred ** 2)
#
#
# loss = loss_u + loss_b + loss_f
# metrics['training_loss_u'] = loss_u.item()
# metrics['training_loss_b'] = loss_b.item()
# metrics['training_loss_f'] = loss_f.item()
# metrics['training_loss'] = loss.item()

# for hessian
model_init = copy.deepcopy(model)

# calculate the hessian eigenvalues and eigenvectors
hessian_x_u = torch.tensor(X_u_train[:, 0:1], requires_grad=True).float().to(device)
hessian_t_u = torch.tensor(X_u_train[:, 1:2], requires_grad=True).float().to(device)
hessian_u = torch.tensor(u_train, requires_grad=True).float().to(device)

hessian_x_f = torch.tensor(X_f_train[:, 0:1], requires_grad=True).float().to(device)
hessian_t_f = torch.tensor(X_f_train[:, 1:2], requires_grad=True).float().to(device)

hessian_x_bc_lb = torch.tensor(bc_lb[:, 0:1], requires_grad=True).float().to(device)
hessian_t_bc_lb = torch.tensor(bc_lb[:, 1:2], requires_grad=True).float().to(device)
hessian_x_bc_ub = torch.tensor(bc_ub[:, 0:1], requires_grad=True).float().to(device)
hessian_t_bc_ub = torch.tensor(bc_ub[:, 1:2], requires_grad=True).float().to(device)

# load loss criterion
criterion = torch.nn.CrossEntropyLoss()

x = torch.tensor(X[:, 0:1], requires_grad=True).float().to(device)
t = torch.tensor(X[:, 1:2], requires_grad=True).float().to(device)

if torch.is_grad_enabled():
    model.opt.zero_grad()
hessian_comp = hessian_pinn(nu, model_init, criterion, data=(x, t), u_data=(hessian_x_u, hessian_t_u, hessian_u),
                            f_data=(hessian_x_f, hessian_t_f),
                            L=args.L,
                            cuda=torch.cuda.is_available())
top_eigenvalues, top_eigenvector = hessian_comp.eigenvalues()
trace = np.mean(hessian_comp.trace())
print("Trace:", np.log(trace))
print("Top eigenvalue: ", np.log(top_eigenvalues[0]))
metrics['hessian_trace'] = trace
metrics['top_eigenvalues'] = top_eigenvalues[0]

if not os.path.exists(args.save_path):
    os.makedirs(args.save_path)
np.save(args.save_path + '/base_metrics.npy', metrics)

sys.exit(0)

if args.seed == args.max_seed - 1:
    # for CKA similarity
    # model
    model_list = []
    for seed in range(args.max_seed):
        path = f"{args.save_model}/{args.system}_u0{args.u0_str}_nu{nu}_beta{beta}_rho{rho}_Nf{args.N_f}_{args.layers}_L{args.L}_source{args.source}_seed{seed}.pt"

        model.restore(path)
        model.net.eval()
        if torch.is_grad_enabled():
            model.opt.zero_grad()
        model_list.append(copy.deepcopy(model))

    # # calculate the CKA similarity
    # count_cka = 0
    # sum_cka = 0
    # linear_cka_matrix = np.zeros((args.max_seed, args.max_seed))
    # for i in range(args.max_seed):
    #     for j in range(args.max_seed):
    #         if j <= i:
    #             linear_cka_matrix[i, j] = 0
    #         else:
    #             count_cka = count_cka + 1
    #             model0 = model_list[i]
    #             model1 = model_list[j]
    #
    #             X_star_test = torch.tensor(X_star, requires_grad=True).float().to(device)
    #
    #             X = model0.net(X_star_test)
    #             Y = model1.net(X_star_test)
    #
    #             np_cka = CKA()
    #             cka_res = np_cka.linear_CKA(X, Y)
    #             linear_cka_matrix[i, j] = cka_res
    #             sum_cka = sum_cka + cka_res
    #             # print('measure finished')
    #
    # metrics['linear_cka_matrix'] = linear_cka_matrix
    # print('cka:', (sum_cka / count_cka).item())
    # # print(metrics)
    #
    # if not os.path.exists(args.save_path):
    #     os.makedirs(args.save_path)
    # np.save(args.save_path + '/cka_metric.npy', metrics)

    # calculate the LMC
    model_list = []
    for seed in range(args.max_seed):
        path = f"{args.save_model}/{args.system}_u0{args.u0_str}_nu{nu}_beta{beta}_rho{rho}_Nf{args.N_f}_{args.layers}_L{args.L}_source{args.source}_seed{seed}.pt"

        model.restore(path)
        model.net.eval()
        if torch.is_grad_enabled():
            model.opt.zero_grad()
        model_list.append(copy.deepcopy(model))

    path = f"{args.save_model}/{args.system}_u0{args.u0_str}_nu{nu}_beta{beta}_rho{rho}_Nf{args.N_f}_{args.layers}_L{args.L}_source{args.source}_seed0.pt"
    model_base = dde.Model(data, net)
    model_base.compile("L-BFGS", lr=args.lr, loss_weights=[1,1,1])
    model_base.restore(path)

    lmc_matrix = {}
    lmc_list = []
    for i in range(len(model_list)):
        lmc_matrix[i] = {}
        for j in range(len(model_list)):
            lmc_matrix[i][j] = {}

            model1 = model_list[i].net.state_dict()
            model2 = model_list[j].net.state_dict()
            # 初始化新 checkpoint 的状态字典
            new_state_dict = OrderedDict()

            error_list = []
            loss_list = []
            for alpha in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
                # 计算线性加权平均
                for key in model1.keys():
                    # 确保键在两个模型中一致
                    if key in model2:
                        new_state_dict[key] = alpha * model1[key] + (1 - alpha) * model2[key]
                    else:
                        raise ValueError(f"Key '{key}' not found in model2")

                # print(new_state_dict)
                # print(model2)

                model = copy.deepcopy(model_base)
                model.net.load_state_dict(new_state_dict)
                model.net.eval()

                loss_u, loss_f = calculate_loss(model, args.system, args.beta, args.nu, args.rho, args.source)
                loss = loss_u + args.L * loss_f
                loss_list.append(loss)
                print('i=', i, 'j=', j,'alpha=', alpha, 'loss=', loss)

                # for test error
                X_star_test = torch.tensor(X_star, requires_grad=True).float().to(device)
                u_pred = model.net(X_star_test)
                u_pred_np = u_pred.detach().cpu().numpy()
                error_u_relative = np.linalg.norm(u_star - u_pred_np, 2) / np.linalg.norm(u_star, 2)
                error_list.append(error_u_relative)


            lmc_matrix[i][j]['loss'] = loss_list
            lmc_matrix[i][j]['error'] = error_list

            # print(loss_list)
            # print(error_list)
            #
            # # 计算模式连通性 mc
            # L_theta = loss_list[0]  # loss when alpha = 0
            # L_theta_prime = loss_list[-1]  # loss when alpha = 1
            #
            # # 找到最大偏差 t*
            # max_deviation = max(abs(0.5 * (L_theta + L_theta_prime) - np.array(loss_list)))
            # mc_value = 0.5 * (L_theta + L_theta_prime) - (0.5 * (L_theta + L_theta_prime) - max_deviation)
            # print(mc_value)
            mc_least_loss = (loss_list[0] + loss_list[-1]) / 2 - max(loss_list)
            mc_most_loss = (loss_list[0] + loss_list[-1]) / 2 - min(loss_list)
            if abs(mc_most_loss) > abs(mc_least_loss):
                lmc = mc_most_loss
            else:
                lmc = mc_least_loss

            lmc_list.append(lmc.item())


    metrics['lmc'] = lmc_list
    metrics['loss'] = lmc_matrix
    print('lmc_list:', lmc_list)
    print('lmc:', np.mean(lmc_list) * 1e2)
    print(metrics)
