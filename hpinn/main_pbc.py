"""Run PINNs for convection/reaction/reaction-diffusion with periodic boundary conditions."""

import argparse
from net_pbc import *
import numpy as np
import os
import random
import torch
from systems_pbc import *
import torch.backends.cudnn as cudnn
from utils import *
from visualize import *
import matplotlib.pyplot as plt
import copy
import sys
import time
import math

from hessian import *
################
# Arguments
################
parser = argparse.ArgumentParser(description='Characterizing/Rethinking PINNs')

parser.add_argument('--system', type=str, default='convection', help='System to study.')
parser.add_argument('--seed', type=int, default=0, help='Random initialization.')
# parser.add_argument('--collocation_seed', type=int, default=100, help='Random initialization.')

parser.add_argument('--N_f', type=int, default=10000, help='Number of collocation points to sample.')
parser.add_argument('--optimizer_name', type=str, default='LBFGS', help='Optimizer of choice.')
parser.add_argument('--lr', type=float, default=1.0, help='Learning rate.')
parser.add_argument('--L', type=float, default=1.0, help='Multiplier on loss f.')

parser.add_argument('--xgrid', type=int, default=256, help='Number of points in the xgrid.')
parser.add_argument('--nt', type=int, default=100, help='Number of points in the tgrid.')
parser.add_argument('--nu', type=float, default=1.0, help='nu value that scales the d^2u/dx^2 term. 0 if only doing advection.')
parser.add_argument('--rho', type=float, default=1.0, help='reaction coefficient for u*(1-u) term.')
parser.add_argument('--beta', type=float, default=60.0, help='beta value that scales the du/dx term. 0 if only doing diffusion.')
parser.add_argument('--u0_str', default='sin(x)', help='str argument for initial condition if no forcing term.')
parser.add_argument('--source', default=0, type=float, help="If there's a source term, define it here. For now, just constant force terms.")

parser.add_argument('--layers', type=str, default='50,50,50,50,1', help='Dimensions/layers of the NN, minus the first layer.')
parser.add_argument('--net', type=str, default='DNN', help='The net architecture that is to be used.')
parser.add_argument('--activation', default='tanh', help='Activation to use in the network.')
parser.add_argument('--loss_style', default='mean', help='Loss for the network (MSE, vs. summing).')

parser.add_argument('--visualize', type=str, default=False, help='Visualize the solution.')
parser.add_argument('--save_model', type=str, default="../hpinn/pinn_model", help='Save the model for analysis later.')
parser.add_argument('--save_path', type=str, default="../hpinn/pinn_fig", help='path to save results.')
parser.add_argument('--max_seed', type=int, default=3, help='seed for group')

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


# CUDA support
if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

nu = args.nu
beta = args.beta
rho = args.rho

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

print('nu', nu, 'beta', beta, 'rho', rho)

# parse the layers list here
orig_layers = args.layers
layers = [int(item) for item in args.layers.split(',')]

############################
# Process data
############################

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

# layers.insert(0, X_u_train.shape[-1])
layers.insert(0, X_u_train.shape[-1] + 1)

############################
# Train the model
############################

set_seed(args.seed) # for weight initialization
model = PhysicsInformedNN_pbc(args.system, X_u_train, u_train, X_f_train, bc_lb, bc_ub, layers, G, nu, beta, rho,
                            args.optimizer_name, args.lr, args.net, args.L, args.activation, args.loss_style)
bet_tmp = time.time_ns()
model.train()
end_tmp = time.time_ns()

metrics = {}

# for test error
u_pred = model.predict(X_star)

error_u_relative = np.linalg.norm(u_star-u_pred, 2)/np.linalg.norm(u_star, 2)
error_u_abs = np.mean(np.abs(u_star - u_pred))
error_u_linf = np.linalg.norm(u_star - u_pred, np.inf)/np.linalg.norm(u_star, np.inf)

print('Error u rel: %e' % (error_u_relative))
print('Error u abs: %e' % (error_u_abs))
print('Error u linf: %e' % (error_u_linf))
print('Training loss: %e' % (model.best_loss))
print('Total cost : %e' % ((end_tmp - bet_tmp) / 1e9))

metrics['Error_u_rel'] = error_u_relative
metrics['Error_u_abs'] = error_u_abs
metrics['Error_u_linf'] = error_u_linf


# visualization
# if args.visualize:
#     if not os.path.exists(path):
#         os.makedirs(path)
#
#     u_pred = u_pred.reshape(len(t), len(x))
#     exact_u(Exact, x, t, nu, beta, rho, orig_layers, args.N_f, args.L, args.source, args.u0_str, args.system, path=path)
#     u_diff(Exact, u_pred, x, t, nu, beta, rho, args.seed, orig_layers, args.N_f, args.L, args.source, args.lr, args.u0_str, args.system, path=path)
#     u_predict(u_vals, u_pred, x, t, nu, beta, rho, args.seed, orig_layers, args.N_f, args.L, args.source, args.lr, args.u0_str, args.system, path=path)

# if args.save_model: # whether or not to save the model
#     if not os.path.exists(args.save_model):
#         os.makedirs(args.save_model)
#     path = f"{args.save_model}/{args.system}_u0{args.u0_str}_nu{nu}_beta{beta}_rho{rho}_Nf{args.N_f}_{args.layers}_L{args.L}_source{args.source}_seed{args.seed}.pt"
#     torch.save(model, path)


# # for training loss
# loss_x_u = torch.tensor(X_u_train[:, 0:1], requires_grad=True).float().to(device)
# loss_t_u = torch.tensor(X_u_train[:, 1:2], requires_grad=True).float().to(device)
# u = torch.tensor(u_train, requires_grad=True).float().to(device)
#
# loss_x_f = torch.tensor(X_f_train[:, 0:1], requires_grad=True).float().to(device)
# loss_t_f = torch.tensor(X_f_train[:, 1:2], requires_grad=True).float().to(device)
#
# loss_x_bc_lb = torch.tensor(bc_lb[:, 0:1], requires_grad=True).float().to(device)
# loss_t_bc_lb = torch.tensor(bc_lb[:, 1:2], requires_grad=True).float().to(device)
# loss_x_bc_ub = torch.tensor(bc_ub[:, 0:1], requires_grad=True).float().to(device)
# loss_t_bc_ub = torch.tensor(bc_ub[:, 1:2], requires_grad=True).float().to(device)
#
# if torch.is_grad_enabled():
#     model.optimizer.zero_grad()
#
# loss_u_pred = model.net_u(loss_x_u, loss_t_u)
# loss_u_pred_lb = model.net_u(loss_x_bc_lb, loss_t_bc_lb)
# loss_u_pred_ub = model.net_u(loss_x_bc_ub, loss_t_bc_ub)
# if nu != 0:
#     loss_u_pred_lb_x, loss_u_pred_ub_x = model.net_b_derivatives(loss_u_pred_lb, loss_u_pred_ub, loss_x_bc_lb, loss_x_bc_ub)
#
# loss_f_pred = model.net_f(loss_x_f, loss_t_f)
#
#
# loss_u = torch.mean((u - loss_u_pred) ** 2)
# loss_b = torch.mean((loss_u_pred_lb - loss_u_pred_ub) ** 2)
# if nu != 0:
#     loss_b += torch.mean((loss_u_pred_lb_x - loss_u_pred_ub_x) ** 2)
# loss_f = torch.mean(loss_f_pred ** 2)
#
# loss = loss_u + loss_b + loss_f
# metrics['training_loss_u'] = loss_u.item()
# metrics['training_loss_b'] = loss_b.item()
# metrics['training_loss_f'] = loss_f.item()
# metrics['training_loss'] = loss.item()
#
# print('F loss : %e' % (loss_f.item()))
# print('U loss : %e' % (loss_u.item()))
# print('Total cost : %e' % ((end_tmp - bet_tmp) / 1e9))

# for hessian
model_init = copy.deepcopy(model.dnn)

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
    model.optimizer.zero_grad()
hessian_comp = hessian_pinn(nu, model_init, criterion, data=(x, t), u_data=(hessian_x_u, hessian_t_u, hessian_u), f_data=(hessian_x_f, hessian_t_f), b_data=(hessian_x_bc_lb, hessian_t_bc_lb, hessian_x_bc_ub, hessian_t_bc_ub), L=args.L, cuda=torch.cuda.is_available())
top_eigenvalues, top_eigenvector = hessian_comp.eigenvalues()
trace = np.mean(hessian_comp.trace())
# 假设 trace 和 top_eigenvalues 已经定义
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
    # model_list = []
    # for seed in range(args.max_seed):
    #     path = f"{args.save_model}/{args.system}_u0{args.u0_str}_nu{nu}_beta{beta}_rho{rho}_Nf{args.N_f}_{args.layers}_L{args.L}_source{args.source}_seed{seed}.pt"
    #
    #     model = torch.load(path, weights_only=False)
    #     model.dnn.eval()
    #     if torch.is_grad_enabled():
    #         model.optimizer.zero_grad()
    #     model_list.append(copy.deepcopy(model))

    # calculate the CKA similarity
    # linear_cka_matrix = np.zeros((args.max_seed, args.max_seed))
    # count_cka = 0
    # sum_cka = 0
    # for i in range(args.max_seed):
    #     for j in range(args.max_seed):
    #         if j <= i:
    #             linear_cka_matrix[i, j] = 0
    #         else:
    #             count_cka = count_cka + 1
    #             model0 = model_list[i]
    #             model1 = model_list[j]
    #
    #             X = model0.predict(X_star)
    #             Y = model1.predict(X_star)
    #
    #             X = torch.tensor(X).float().to(device)
    #             Y = torch.tensor(Y).float().to(device)
    #
    #             np_cka = CKA()
    #             cka_res = np_cka.linear_CKA(X, Y)
    #             linear_cka_matrix[i, j] = cka_res
    #             sum_cka = sum_cka + cka_res
    #
    # metrics['linear_cka_matrix'] = linear_cka_matrix
    # print('cka:', (sum_cka / count_cka).item())
    #
    # if not os.path.exists(args.save_path):
    #     os.makedirs(args.save_path)
    # np.save(args.save_path + '/cka_metric.npy', linear_cka_matrix)

    # model
    path = f"{args.save_model}/{args.system}_u0{args.u0_str}_nu{nu}_beta{beta}_rho{rho}_Nf{args.N_f}_{args.layers}_L{args.L}_source{args.source}_seed{0}.pt"
    model_base = torch.load(path, weights_only=False)

    # calculate the LMC
    lmc_matrix = {}
    avg_mc_loss = 0
    avg_mc_error = 0

    model_list = []
    for seed in range(args.max_seed):
        path = f"{args.save_model}/{args.system}_u0{args.u0_str}_nu{nu}_beta{beta}_rho{rho}_Nf{args.N_f}_{args.layers}_L{args.L}_source{args.source}_seed{args.seed}.pt"

        model = torch.load(path, weights_only=False)
        model.dnn.eval()
        if torch.is_grad_enabled():
            model.optimizer.zero_grad()
        model_list.append(copy.deepcopy(model.dnn))

    for i in range(args.max_seed):
        lmc_matrix[i] = {}
        for j in range(args.max_seed):
            lmc_matrix[i][j] = {}

            model1 = model_list[i].state_dict()
            model2 = model_list[j].state_dict()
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

                model = copy.deepcopy(model_base)
                model.dnn.load_state_dict(new_state_dict)
                model.dnn.eval()

                # calculate the hessian eigenvalues and eigenvectors
                lmc_x_u = torch.tensor(X_u_train[:, 0:1], requires_grad=True).float().to(device)
                lmc_t_u = torch.tensor(X_u_train[:, 1:2], requires_grad=True).float().to(device)
                lmc_u = torch.tensor(u_train, requires_grad=True).float().to(device)

                lmc_x_f = torch.tensor(X_f_train[:, 0:1], requires_grad=True).float().to(device)
                lmc_t_f = torch.tensor(X_f_train[:, 1:2], requires_grad=True).float().to(device)

                lmc_x_bc_lb = torch.tensor(bc_lb[:, 0:1], requires_grad=True).float().to(device)
                lmc_t_bc_lb = torch.tensor(bc_lb[:, 1:2], requires_grad=True).float().to(device)
                lmc_x_bc_ub = torch.tensor(bc_ub[:, 0:1], requires_grad=True).float().to(device)
                lmc_t_bc_ub = torch.tensor(bc_ub[:, 1:2], requires_grad=True).float().to(device)

                if torch.is_grad_enabled():
                    model.optimizer.zero_grad()

                u_pred = model.net_u(lmc_x_u, lmc_t_u)
                u_pred_lb = model.net_u(lmc_x_bc_lb, lmc_t_bc_lb)
                u_pred_ub = model.net_u(lmc_x_bc_ub, lmc_t_bc_ub)
                if nu != 0:
                    u_pred_lb_x, u_pred_ub_x = model.net_b_derivatives(u_pred_lb, u_pred_ub, lmc_x_bc_lb, lmc_x_bc_ub)
                f_pred = model.net_f(lmc_x_f, lmc_t_f)

                loss_u = torch.mean((lmc_u - u_pred) ** 2)
                loss_b = torch.mean((u_pred_lb - u_pred_ub) ** 2)
                if nu != 0:
                    loss_b += torch.mean((u_pred_lb_x - u_pred_ub_x) ** 2)
                loss_f = torch.mean(f_pred ** 2)

                loss = loss_u + loss_b + args.L * loss_f
                loss_list.append(loss.item())

                # for test error
                u_pred = model.predict(X_star)
                error_u_relative = np.linalg.norm(u_star - u_pred, 2) / np.linalg.norm(u_star, 2)
                error_list.append(error_u_relative)

            lmc_matrix[i][j]['loss'] = loss_list
            lmc_matrix[i][j]['error'] = error_list


            # # 计算模式连通性 mc
            # L_theta = loss_list[0]  # loss when alpha = 0
            # L_theta_prime = loss_list[-1]  # loss when alpha = 1
            #
            # # 找到最大偏差 t*
            # deviation = 0.5 * (L_theta + L_theta_prime) - np.array(loss_list)
            # max_deviation = max(abs(0.5 * (L_theta + L_theta_prime) - np.array(loss_list)))
            # mc_value = 0.5 * (L_theta + L_theta_prime) - (0.5 * (L_theta + L_theta_prime) - max_deviation)
            # print('mc_value:', mc_value)

            mc_least_loss = (loss_list[0] + loss_list[-1]) / 2 - max(loss_list)
            mc_most_loss = (loss_list[0] + loss_list[-1]) / 2 - min(loss_list)
            if abs(mc_most_loss) > abs(mc_least_loss):
                lmc = mc_most_loss
            else:
                lmc = mc_least_loss

            if abs(lmc) > abs(avg_mc_loss):
                avg_mc_loss = lmc

            # mc_least_loss = (loss_list[0] + loss_list[-1]) / 2 - max(loss_list)
            # mc_most_loss = (loss_list[0] + loss_list[-1]) / 2 - min(loss_list)
            # mc_loss = max(mc_least_loss, mc_most_loss)
            # avg_mc_loss = avg_mc_loss + mc_loss
            #
            # mc_least_error = (error_list[0] + error_list[-1]) / 2 - max(error_list)
            # mc_most_error = (error_list[0] + error_list[-1]) / 2 - min(error_list)
            # mc_error = max(mc_least_error, mc_most_error)
            # avg_mc_error = avg_mc_error + mc_error

        # avg_mc_loss = avg_mc_loss / (args.max_seed ** 2)
        # avg_mc_error = avg_mc_error / (args.max_seed ** 2)
        # metrics['mc_loss'] = avg_mc_loss
        # metrics['mc_error'] = avg_mc_error
        # print('lmc:', avg_mc_loss * 1e2)
        # print('mc_error:', avg_mc_error)

    print('lmc:', avg_mc_loss * 1e2)
    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)
    np.save(args.save_path + '/lmc_metric.npy', lmc_matrix)