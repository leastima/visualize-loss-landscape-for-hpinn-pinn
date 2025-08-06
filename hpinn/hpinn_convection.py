# import deepxde as dde
# import numpy as np
# import argparse
# from net_pbc import *
# import numpy as np
# import os
# import random
# import torch
# from systems_pbc import *
# import torch.backends.cudnn as cudnn
# from utils import *
# from visualize import *
# import matplotlib.pyplot as plt
# import copy
# import sys
#
# from pyhessian import *
#
# class dde_PhysicsInformedNN_pbc(dde.Model):
#     """PINNs (convection/diffusion/reaction) for periodic boundary conditions."""
#     def __init__(self, data, net, activation='tanh', lr=0.001, loss_style='mean'):
#         super().__init__(data, net)
#
#         # 初始化参数
#         self.activation = activation
#         self.lr = lr
#         self.loss_style = loss_style
#
#         self.net = net
#         self.dnn = self.net
#         self.dnn = self.create_network(layers)
#         self.optimizer = torch.optim.Adam(self.dnn.parameters(), lr=self.lr)
#
#     def create_network(self, layers):
#         # 创建 DNN 网络
#         model = torch.nn.Sequential()
#         for i in range(len(layers) - 1):
#             model.add_module(f'linear_{i}', torch.nn.Linear(layers[i], layers[i + 1]))
#             if self.activation == 'tanh':
#                 model.add_module(f'activation_{i}', torch.nn.Tanh())
#             elif self.activation == 'relu':
#                 model.add_module(f'activation_{i}', torch.nn.ReLU())
#             # 添加更多激活函数选项
#         return model
#
#     def net_u(self, x, t):
#         """The standard DNN that takes (x,t) --> u."""
#         u = self.dnn(torch.cat([x, t], dim=1))
#         return u
#
#     def net_f(self, x, t):
#         """ Autograd for calculating the residual for different systems."""
#         u = self.net_u(x, t)
#         u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), retain_graph=True, create_graph=True)[0]
#         u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), retain_graph=True, create_graph=True)[0]
#         u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), retain_graph=True, create_graph=True)[0]
#
#         # 根据系统定义 residual
#         if 'convection' in self.system:
#             f = u_t - self.nu * u_xx + self.beta * u_x - self.G
#         # 添加其他系统的 residual 计算
#         return f
#
#     def loss(self):
#         """计算损失."""
#         u_pred = self.net_u(self.x_u, self.t_u)
#         f_pred = self.net_f(self.x_f, self.t_f)
#
#         loss_u = torch.mean((self.u - u_pred) ** 2)
#         loss_f = torch.mean(f_pred ** 2)
#
#         if self.loss_style == 'mean':
#             loss = loss_u + loss_f
#         elif self.loss_style == 'sum':
#             loss = torch.sum(loss_u) + torch.sum(loss_f)
#
#         return loss
#
#     def train(self, epochs=1000, verbose=True):
#         """训练模型."""
#         # losshistory, train_state = super().train(epochs=epochs, verbose=verbose)
#         # return losshistory, train_state
#         for epoch in range(epochs):
#             self.optimizer.zero_grad()
#             loss_value = self.loss()
#             loss_value.backward()
#             self.optimizer.step()
#             if epoch % 100 == 0:
#                 print(f'Epoch {epoch}, Loss: {loss_value.item()}')
#
#
# ################
# # Arguments
# ################
# parser = argparse.ArgumentParser(description='Characterizing/Rethinking PINNs')
#
# parser.add_argument('--system', type=str, default='convection', help='System to study.')
# parser.add_argument('--seed', type=int, default=0, help='Random initialization.')
# parser.add_argument('--collocation_seed', type=int, default=0, help='Random initialization.')
#
# parser.add_argument('--N_f', type=int, default=100, help='Number of collocation points to sample.')
# parser.add_argument('--optimizer_name', type=str, default='LBFGS', help='Optimizer of choice.')
# parser.add_argument('--lr', type=float, default=1.0, help='Learning rate.')
# parser.add_argument('--L', type=float, default=1.0, help='Multiplier on loss f.')
#
# parser.add_argument('--xgrid', type=int, default=256, help='Number of points in the xgrid.')
# parser.add_argument('--nt', type=int, default=100, help='Number of points in the tgrid.')
# parser.add_argument('--nu', type=float, default=1.0, help='nu value that scales the d^2u/dx^2 term. 0 if only doing advection.')
# parser.add_argument('--rho', type=float, default=1.0, help='reaction coefficient for u*(1-u) term.')
# parser.add_argument('--beta', type=float, default=1.0, help='beta value that scales the du/dx term. 0 if only doing diffusion.')
# parser.add_argument('--u0_str', default='sin(x)', help='str argument for initial condition if no forcing term.')
# parser.add_argument('--source', default=0, type=float, help="If there's a source term, define it here. For now, just constant force terms.")
#
# parser.add_argument('--layers', type=str, default='50,50,50,50,1', help='Dimensions/layers of the NN, minus the first layer.')
# parser.add_argument('--net', type=str, default='DNN', help='The net architecture that is to be used.')
# parser.add_argument('--activation', default='tanh', help='Activation to use in the network.')
# parser.add_argument('--loss_style', default='mean', help='Loss for the network (MSE, vs. summing).')
#
# parser.add_argument('--visualize', default=True, help='Visualize the solution.')
# parser.add_argument('--save_model', default="save_models", help='Save the model for analysis later.')
# parser.add_argument('--save_path', type=str, help='path to save results.')
#
# args = parser.parse_args()
#
# # CUDA support
# if torch.cuda.is_available():
#     device = torch.device('cuda')
# else:
#     device = torch.device('cpu')
#
# nu = args.nu
# beta = args.beta
# rho = args.rho
#
# if args.system == 'diffusion': # just diffusion
#     beta = 0.0
#     rho = 0.0
# elif args.system == 'convection':
#     nu = 0.0
#     rho = 0.0
# elif args.system == 'rd': # reaction-diffusion
#     beta = 0.0
# elif args.system == 'reaction':
#     nu = 0.0
#     beta = 0.0
#
# print('nu', nu, 'beta', beta, 'rho', rho)
#
# # parse the layers list here
# orig_layers = args.layers
# layers = [int(item) for item in args.layers.split(',')]
#
# ############################
# # Process data
# ############################
#
# x = np.linspace(0, 2*np.pi, args.xgrid, endpoint=False).reshape(-1, 1) # not inclusive
# t = np.linspace(0, 1, args.nt).reshape(-1, 1)
# X, T = np.meshgrid(x, t) # all the X grid points T times, all the T grid points X times
# X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None])) # all the x,t "test" data
#
# # remove initial and boundaty data from X_star
# t_noinitial = t[1:]
# # remove boundary at x=0
# x_noboundary = x[1:]
# X_noboundary, T_noinitial = np.meshgrid(x_noboundary, t_noinitial)
# X_star_noinitial_noboundary = np.hstack((X_noboundary.flatten()[:, None], T_noinitial.flatten()[:, None]))
# print(X_star_noinitial_noboundary.shape)
#
# # sample collocation points only from the interior (where the PDE is enforced)
# X_f_train = sample_random(X_star_noinitial_noboundary, args.N_f, seed=args.collocation_seed)
#
# if 'convection' in args.system or 'diffusion' in args.system:
#     u_vals = convection_diffusion(args.u0_str, nu, beta, args.source, args.xgrid, args.nt)
#     G = np.full(X_f_train.shape[0], float(args.source))
# elif 'rd' in args.system:
#     u_vals = reaction_diffusion_discrete_solution(args.u0_str, nu, rho, args.xgrid, args.nt)
#     G = np.full(X_f_train.shape[0], float(args.source))
# elif 'reaction' in args.system:
#     u_vals = reaction_solution(args.u0_str, rho, args.xgrid, args.nt)
#     G = np.full(X_f_train.shape[0], float(args.source))
# else:
#     print("WARNING: System is not specified.")
#
# u_star = u_vals.reshape(-1, 1) # Exact solution reshaped into (n, 1)
# Exact = u_star.reshape(len(t), len(x)) # Exact on the (x,t) grid
#
# xx1 = np.hstack((X[0:1,:].T, T[0:1,:].T)) # initial condition, from x = [-end, +end] and t=0
# uu1 = Exact[0:1,:].T # u(x, t) at t=0
# bc_lb = np.hstack((X[:,0:1], T[:,0:1])) # boundary condition at x = 0, and t = [0, 1]
# uu2 = Exact[:,0:1] # u(-end, t)
#
# # generate the other BC, now at x=2pi
# t = np.linspace(0, 1, args.nt).reshape(-1, 1)
# x_bc_ub = np.array([2*np.pi]*t.shape[0]).reshape(-1, 1)
# bc_ub = np.hstack((x_bc_ub, t))
#
# u_train = uu1 # just the initial condition
# X_u_train = xx1 # (x,t) for initial condition
#
# layers.insert(0, X_u_train.shape[-1])
#
# # 定义对流方程: du/dx + beta * du/dt = 0
# def convection_pde(beta):
#     def pde(x, u):
#         du_dx = dde.grad.jacobian(u, x, i=0, j=0)  # du/dx (x 是第0维)
#         du_dt = dde.grad.jacobian(u, x, i=0, j=1)  # du/dt (t 是第1维)
#         return du_dx + beta * du_dt
#     return pde
#
# # 定义时空几何体
# geom_space = dde.geometry.Interval(0, 2 * np.pi)
# timedomain = dde.geometry.TimeDomain(0, 1)
# geomtime = dde.geometry.GeometryXTime(geom_space, timedomain)
#
# # 初始条件: u(x, 0) = sin(x)
# def initial_condition(x):
#     return np.sin(x[:, 0:1])  # x的格式为 [x, t], 提取空间维度x[:,0]
#
# def on_initial(x, on_initial):
#     return np.isclose(x[1], 0)
#
# ic = dde.IC(
#     geomtime,  # 使用时空几何体
#     initial_condition,
#     on_initial,
#     component=0  # 第0个输出变量
# )
#
# # 周期性边界条件: u(0, t) = u(2π, t)
# def periodic_boundary(x, on_boundary):
#     return np.isclose(x[0], 0) or np.isclose(x[0], 2 * np.pi)
#
# bc = dde.icbc.PeriodicBC(
#     geomtime,  # 使用时空几何体
#     component_x=0,  # 第0个输出变量
#     derivative_order=0,  # 函数值周期性
#     on_boundary=periodic_boundary
# )
#
# # 定义数据
# data = dde.data.TimePDE(
#     geomtime,
#     convection_pde(args.beta),
#     # [ic, bc],
#     [],
#     num_domain=20000,
#     num_boundary=1000,
#     num_initial=1000,
# )
# print(data)
#
# # # 定义网络及硬约束（周期性边界）
# # def output_transform(x, u):
# #     # 硬约束: 强制 u(0, t) = u(2π, t)
# #     x_x = x[:, 0:1]  # 空间坐标
# #     return x_x * (2 * np.pi - x_x) * u + np.sin(x_x)  # 示例变换，具体形式需调整
# #
# # net = dde.nn.FNN([2] + [64] * 3 + [1], "tanh", "Glorot normal")
# # net.apply_output_transform(output_transform)
# #
# # model = dde.Model(data, net)
# # model.compile("adam", lr=0.001)
# # losshistory, train_state = model.train(epochs=10000)
#
# # net = dde.maps.PFNN([2] + [[50] * 1] * 3 + [1], "tanh", "Glorot normal")
# net = dde.nn.FNN([2] + [50] * 4 + [1], "tanh", "Glorot normal")
# # model = dde.Model(data, net)
# layers = [2, 50, 50, 50, 1]  # 网络层
# model = dde_PhysicsInformedNN_pbc(data, net)
# print(model)
#
# def l2_relative_error_1(y_true, y_pred):
#     return dde.metrics.nanl2_relative_error(y_true, y_pred)
#
#
# model.compile(
#     "L-BFGS-B",
#     lr=args.lr,
#     # metrics=[l2_relative_error_1],
# )
# losshistory, train_state = model.train(epochs=500, verbose=True)
#
# dde.saveplot(losshistory, train_state, issave=False, isplot=False)
#
# u_pred = model.predict(X_star)
# print(u_pred)
#
# error_u_relative = np.linalg.norm(u_star-u_pred, 2)/np.linalg.norm(u_star, 2)
# error_u_abs = np.mean(np.abs(u_star - u_pred))
# error_u_linf = np.linalg.norm(u_star - u_pred, np.inf)/np.linalg.norm(u_star, np.inf)
#
# print('Error u rel: %e' % (error_u_relative))
# print('Error u abs: %e' % (error_u_abs))
# print('Error u linf: %e' % (error_u_linf))
#
# # visualization
# if args.visualize:
#     # path = args.save_path
#     path='fig'
#     if not os.path.exists(path):
#         os.makedirs(path)
#
#     u_pred = u_pred.reshape(len(t), len(x))
#     exact_u(Exact, x, t, nu, beta, rho, orig_layers, args.N_f, args.L, args.source, args.u0_str, args.system, path=path)
#     u_diff(Exact, u_pred, x, t, nu, beta, rho, args.seed, orig_layers, args.N_f, args.L, args.source, args.lr, args.u0_str, args.system, path=path)
#     u_predict(u_vals, u_pred, x, t, nu, beta, rho, args.seed, orig_layers, args.N_f, args.L, args.source, args.lr, args.u0_str, args.system, path=path)
#
#
