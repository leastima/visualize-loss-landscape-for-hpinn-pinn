import deepxde as dde
import numpy as np
from systems_pbc import *
from utils import *
from visualize import *
import argparse

# 参数设置
parser = argparse.ArgumentParser()
parser.add_argument('--system', type=str, default='convection', help='System to study.')
parser.add_argument('--seed', type=int, default=0, help='Random initialization.')
parser.add_argument('--collocation_seed', type=int, default=0, help='Random initialization.')
parser.add_argument('--N_f', type=int, default=100)
parser.add_argument('--lr', type=float, default=1.0)
parser.add_argument('--xgrid', type=int, default=256)
parser.add_argument('--nt', type=int, default=100)
parser.add_argument('--nu', type=float, default=0.0)
parser.add_argument('--beta', type=float, default=30.0)
parser.add_argument('--u0_str', default='sin(x)', help='str argument for initial condition if no forcing term.')
parser.add_argument('--source', default=0, type=float, help="If there's a source term, define it here. For now, just constant force terms.")
parser.add_argument('--layers', type=str, default='50,50,50,50')
parser.add_argument('--activation', default='tanh')
args = parser.parse_args()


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
X_f_train = sample_random(X_star_noinitial_noboundary, args.N_f, seed=args.collocation_seed)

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

# 定义数据对象
data = dde.data.TimePDE(
    geomtime,
    pde,
    [],
    num_domain=args.N_f,
    num_initial=args.xgrid,
    num_boundary=args.nt * 2,
    solution=None
)

# 定义初始条件函数
def initial_condition(x):
    return np.sin(x[:, 0:1])  # u(0,x) = sin(x)

# 修改数据生成方式
data = dde.data.TimePDE(
    geomtime,
    pde,
    [
        dde.icbc.IC(geomtime, initial_condition, lambda _, on_initial: on_initial),  # 初始条件
        dde.icbc.PeriodicBC(geomtime, 0, lambda x, _: np.isclose(x[0], 0)),  # 周期性边界
    ],
    num_domain=args.N_f,
    num_initial=args.xgrid,
    num_boundary=args.nt*2
)

# 构建神经网络
layers = [2] + list(map(int, args.layers.split(','))) + [1]
net = dde.nn.FNN(layers, args.activation, "Glorot normal")

# 定义模型
model = dde.Model(data, net)


class GradientMonitor(dde.callbacks.Callback):
    def on_epoch_end(self):
        if self.model.train_state.step % 100 == 0:
            grads = []
            for param in self.model.net.parameters():
                if param.grad is not None:
                    grads.append(param.grad.norm().numpy())
            print(f"当前轮次", self.model.train_state.step)
            print(f"梯度均值：{np.mean(grads):.2e}")

            # 获取并打印训练损失和预测
            self.loss_train = self.model.train_state.loss_train  # 当前训练损失
            self.y_pred_train = self.model.train_state.y_pred_train  # 训练集预测
            print(f"当前训练损失：", self.loss_train)
            print(f"当前测试损失：", self.model.train_state.loss_test)
            # print(f"当前训练预测：")  # 打印前5个预测值

            # # 如果有测试数据，获取并打印测试损失和预测
            # if hasattr(self.model, 'test_data'):
            #     self.loss_test = self.model.test_data.loss()  # 获取测试损失
            #     self.y_pred_test = self.model.predict(self.model.test_data.X)  # 测试集预测
            #     print(f"当前测试损失：{self.loss_test:.6e}")
            #     print(f"当前测试预测：{self.y_pred_test[:5]}")  # 打印前5个预测值


# 修改训练配置
model.compile("L-BFGS", lr=args.lr, loss_weights=[1, 1, 1])  # 添加loss权重
model.train(iterations=5000,
           callbacks=[dde.callbacks.EarlyStopping(patience=1000),
                      dde.callbacks.ModelCheckpoint("model.ckpt", save_better_only=True),
                      GradientMonitor()
                      ])
model.compile("L-BFGS")
losshistory, train_state = model.train()

# 验证结果
u_pred = model.predict(X_star)

# 计算误差（需要真实解数据）
error_u_relative = np.linalg.norm(u_star-u_pred, 2)/np.linalg.norm(u_star, 2)
print('Relative L2 error:', error_u_relative)

# 可视化等后续代码...
# dde.utils.plot_loss_history(losshistory)
# dde.utils.plot_best_state(train_state)