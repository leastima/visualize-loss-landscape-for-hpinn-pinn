"""Run PINNs for convection/reaction/reaction-diffusion with periodic boundary conditions."""

import argparse
import numpy as np
from sympy import false

from hpinn_label_net import *
# from net_pbc import *
import pandas as pd
import os
import random
import torch
from systems_pbc import *
import torch.backends.cudnn as cudnn
from utils import *
from visualize import *
from sqp_optim import *
import matplotlib.pyplot as plt
import copy
import sys
import time
import json
import math

from pyhessian import *
################
# Arguments
################
parser = argparse.ArgumentParser(description='Characterizing/Rethinking PINNs')

parser.add_argument('--system', type=str, default='convection', help='System to study.')
parser.add_argument('--seed', type=int, default=0, help='Random initialization.')

parser.add_argument('--N_f', type=int, default=100, help='Number of collocation points to sample.')
parser.add_argument('--M_pretrain', type=int, default=0, help='Number of collocation points to sample.')
parser.add_argument('--M_train', type=int, default=0, help='Number of collocation points to sample.')
parser.add_argument('--optimizer_name', type=str, default='LBFGS', help='Optimizer of choice.')
parser.add_argument('--optimizer_group', type=int, default=0, help='Optimizer of choice.')
parser.add_argument('--lr', type=float, default=1.0, help='Learning rate.')
parser.add_argument('--L', type=float, default=1.0, help='Multiplier on loss f.')

parser.add_argument('--xgrid', type=int, default=256, help='Number of points in the xgrid.')
parser.add_argument('--nt', type=int, default=100, help='Number of points in the tgrid.')
parser.add_argument('--nu', type=float, default=1.0, help='nu value that scales the d^2u/dx^2 term. 0 if only doing advection.')
parser.add_argument('--rho', type=float, default=1.0, help='reaction coefficient for u*(1-u) term.')
parser.add_argument('--beta', type=float, default=5.0, help='beta value that scales the du/dx term. 0 if only doing diffusion.')
parser.add_argument('--u0_str', default='sin(x)', help='str argument for initial condition if no forcing term.')
parser.add_argument('--source', default=0, type=float, help="If there's a source term, define it here. For now, just constant force terms.")

parser.add_argument('--layers', type=str, default='50,50,50,50,1', help='Dimensions/layers of the NN, minus the first layer.')
parser.add_argument('--net', type=str, default='DNN', help='The net architecture that is to be used.')
# parser.add_argument('--net', type=str, default='../hpinn/hpinn_model/convection_u0sin(x)_nu0.0_beta30_rho0.0_Nf150_50,50,50,50,1_L1.0_source0_seed1.pt', help='The net architecture that is to be used.')
parser.add_argument('--activation', default='tanh', help='Activation to use in the network.')
parser.add_argument('--loss_style', default='mean', help='Loss for the network (MSE, vs. summing).')

parser.add_argument('--visualize', type=str, default=0, help='Visualize the solution.')
parser.add_argument('--save_model', type=str, default="../hpinn/hpinn_model", help='Save the model for analysis later.')
parser.add_argument('--save_path', type=str, default="../hpinn/hpinn_fig", help='path to save results.')
parser.add_argument('--seed_num', type=int, default=5, help='seed for group')

parser.add_argument('--hc', type=str, default='none', help='hc method')
# parser.add_argument('--hc', type=str, default='alm', help='hc method')
# parser.add_argument('--hc', type=str, default='sqp', help='hc method')
# parser.add_argument('--hc', type=str, default='trsqp', help='hc method')

parser.add_argument('--alm_mu', type=float, default=2, help='hc method')
parser.add_argument('--alm_lmd', type=float, default=0, help='hc method')
parser.add_argument('--alm_beta', type=float, default=1.2, help='hc method')
parser.add_argument('--alm_iter', type=int, default=50, help='hc method')
parser.add_argument('--alm_epoch', type=int, default=0, help='hc method')
parser.add_argument('--alm_hc', type=str, default='bi', help='hc method')
parser.add_argument('--alm_L', type=float, default=500, help='hc method')

parser.add_argument('--storage', type=int, default=0, help='load from storage')
parser.add_argument('--cuda_id', type=str, default='cpu', help='load from storage')

parser.add_argument('--refresh_lr', type=int, default=1, help='load from storage')
parser.add_argument('--regularization', type=str, default='none', help='load from storage')
parser.add_argument('--regu_weight', type=float, default=0, help='load from storage')
parser.add_argument('--dropout', type=float, default=0, help='load from storage')

args = parser.parse_args()

print('!param alm_beta :', args.alm_beta)
print('!param alm_iter :', args.alm_iter)
print('!param pinn_L :', args.L)
print('!param alm_L :', args.alm_L)
print('!param cuda_id :', args.cuda_id)
print('!param regu_weight :', args.regu_weight)

# if args.loss_style == 'mean':
#     if args.N_f <= 2000:
#         args.alm_L = 5000
#     elif args.N_f <= 5000:
#         args.alm_L = 500
#     elif args.N_f > 5000:
#         args.alm_L = 50
#
# if args.N_f < 1000:
#     args.alm_L = 50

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
    device = torch.device(args.cuda_id)
# elif torch.mps.is_available():
#     device = torch.device('mps')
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
# print(X_star_noinitial_noboundary.shape)

# sample collocation points only from the interior (where the PDE is enforced)
# set_seed(args.seed)
X_f_train = sample_random(X_star_noinitial_noboundary, args.N_f, seed=args.seed)
X_pre_train = sample_random(X_star_noinitial_noboundary, args.M_pretrain, seed=args.seed)

if 'convection' in args.system or 'diffusion' in args.system:
    u_vals = convection_diffusion(args.u0_str, nu, beta, args.source, args.xgrid, args.nt)
    G = np.full(X_f_train.shape[0], float(args.source))
    pre_G = np.full(X_pre_train.shape[0], float(args.source))
elif 'rd' in args.system:
    u_vals = reaction_diffusion_discrete_solution(args.u0_str, nu, rho, args.xgrid, args.nt)
    G = np.full(X_f_train.shape[0], float(args.source))
elif 'reaction' in args.system:
    u_vals = reaction_solution(args.u0_str, rho, args.xgrid, args.nt)
    G = np.full(X_f_train.shape[0], float(args.source))
else:
    print("WARNING: System is not specified.")

# !!!!pre
# # 随机生成索引
set_seed(args.seed)
indices = np.random.choice(X_star.shape[0], size=args.M_train, replace=False)
X_d_train = X_star[indices]
noise_level = 0.01
noise = torch.empty(args.M_train).uniform_(-noise_level, noise_level)
labels = (u_vals[indices].copy() + noise.numpy()).reshape(-1, 1)
# labels = None

# sorted_indices = np.argsort(indices)
# sorted_labels = labels[sorted_indices]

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

# !!!!!!!!
# bc_lb_org = bc_lb.copy()
# bc_ub_org = bc_ub.copy()
# bc_indices = np.random.choice(bc_lb_org.shape[0], size=min(args.M_pretrain, 100), replace=False)
# # bc_indices = np.random.choice(bc_lb_org.shape[0], size=100, replace=False)
# bc_lb = bc_lb[bc_indices]
# bc_ub = bc_ub[bc_indices]
#
# u_train_org = u_train.copy()
# x_u_train_org = X_u_train.copy()
# ic_indices = np.random.choice(u_train_org.shape[0], size=min(args.M_pretrain, 256), replace=False)
# # ic_indices = np.random.choice(u_train_org.shape[0], size=200, replace=False)
# u_train = u_train[ic_indices]
# X_u_train = X_u_train[ic_indices]

layers.insert(0, X_u_train.shape[-1])

############################
# Train the model
############################
torch.autograd.set_detect_anomaly(True)
this_hc = "none"
set_seed(args.seed) # for weight initialization
# model = PhysicsInformedNN_pbc(args.system, X_u_train, u_train, X_f_train, bc_lb, bc_ub, layers, G, nu, beta, rho,
#                             args.optimizer_name, args.lr, args.net, args.L, args.activation, args.loss_style, hc = this_hc, alm_hc=args.alm_hc)
# model = PhysicsInformedNN_pbc(args.system, X_u_train, u_train, X_f_train, bc_lb, bc_ub, layers, G, nu, beta, rho,
#                             args.optimizer_name, args.lr, args.net, X_d_train, labels, args.L, args.activation, args.loss_style, hc = this_hc, record=0, alm_hc=args.alm_hc)
model = PhysicsInformedNN_pbc(args.system, X_u_train, u_train, X_f_train, bc_lb, bc_ub, X_star, u_star, layers, G, nu, beta, rho,
                            args.optimizer_name, args.lr, args.net, X_d_train, None, args.L, args.activation, args.loss_style, hc = this_hc, record=0, alm_hc=args.alm_hc, alm_L=args.alm_L, cuda_id = args.cuda_id,
                              regularization=args.regularization, regu_weight=args.regu_weight, dropout=args.dropout)
bet_tmp = time.time_ns()

finish = 0
if args.net == 'DNN' and args.storage == 0:
    if args.optimizer_group == 0:
        path = args.save_model + '/' + args.hc
        model_path = f"{path}/{args.system}_u0{args.u0_str}_nu{nu}_beta{beta}_rho{rho}_Nf{args.N_f}_{args.layers}_L{args.L}_source{args.source}_seed{args.seed}_{args.hc}_mu_{args.alm_mu}_iter{args.alm_iter}_item{args.alm_hc}.pt"

        # if os.path.exists(model_path):
        #     model = torch.load(model_path, weights_only=False, map_location=torch.device('cpu'))
        #     model.dnn.eval()
        #     finish = 1
        # else:
        if 1:
            model.compile('LBFGS')
            model.train()
    elif args.optimizer_group == 1:
        model.compile('Adam', 0.01)
        model.train()
    elif args.optimizer_group == 2:
        model.compile('Adam', 0.01)
        model.train()
        model.compile('LBFGS')
        model.train()
    elif args.optimizer_group == 3:
        model.compile('Adam', 0.001)
        model.train()
    elif args.optimizer_group == 4:
        model.compile('Adam', 0.001)
        model.train()
        model.compile('LBFGS')
        model.train()

# !!!!!!!!
# labels = u_vals[indices].reshape(-1, 1)
# model.labels = torch.tensor(labels, requires_grad=True).float().to(device)
#
# model.x_f = torch.tensor(X_f_train[:, 0:1], requires_grad=True).float().to(device)
# model.t_f = torch.tensor(X_f_train[:, 1:2], requires_grad=True).float().to(device)
# model.G = torch.tensor(G, requires_grad=True).float().to(device)
# model.G = model.G.reshape(-1, 1)
#
# bc_indices = np.random.choice(bc_lb_org.shape[0], size=min(args.N_f, 100), replace=False)
# bc_lb = bc_lb_org[bc_indices]
# bc_ub = bc_ub_org[bc_indices]
# model.x_bc_lb = torch.tensor(bc_lb[:, 0:1], requires_grad=True).float().to(device)
# model.t_bc_lb = torch.tensor(bc_lb[:, 1:2], requires_grad=True).float().to(device)
# model.x_bc_ub = torch.tensor(bc_ub[:, 0:1], requires_grad=True).float().to(device)
# model.t_bc_ub = torch.tensor(bc_ub[:, 1:2], requires_grad=True).float().to(device)
#
# ic_indices = np.random.choice(u_train_org.shape[0], size=min(args.N_f, 256), replace=False)
# u_train = u_train_org[ic_indices]
# X_u_train = x_u_train_org[ic_indices]
# model.x_u = torch.tensor(X_u_train[:, 0:1], requires_grad=True).float().to(device)
# model.t_u = torch.tensor(X_u_train[:, 1:2], requires_grad=True).float().to(device)
# model.u = torch.tensor(u_train, requires_grad=True).float().to(device)

def alm(model, mu, beta, iter=20):
    # model.lambda_all = torch.tensor(np.zeros((len(model.x_f) + len(model.x_bc_lb) + len(model.x_u), 1))).float().to(device)
    # model.lambda_f = torch.tensor(np.zeros((len(model.x_f), 1))).float().to(device)
    # model.lambda_b = torch.tensor(np.zeros((len(model.x_bc_lb), 1))).float().to(device)
    # model.lambda_i = torch.tensor(np.zeros((len(model.x_u), 1))).float().to(device)

    model.lambda_all = args.alm_lmd * torch.tensor(np.ones(((len(model.x_f) + len(model.x_bc_lb) + len(model.x_u)), 1))).float().to(device)
    model.lambda_f = args.alm_lmd * torch.tensor(np.ones((len(model.x_f), 1))).float().to(device).requires_grad_()
    model.lambda_b = args.alm_lmd * torch.tensor(np.ones((len(model.x_bc_lb), 1))).float().to(device).requires_grad_()
    model.lambda_i = args.alm_lmd * torch.tensor(np.ones((len(model.x_u), 1))).float().to(device).requires_grad_()

    model.mu_all = mu
    model.mu_f = mu
    model.mu_b = mu
    model.mu_i = mu

    if iter == 0:
        return []

    if torch.is_grad_enabled():
        model.optimizer.zero_grad()

    best_param = torch.cat([p.data.view(-1) for p in model.dnn.parameters()])
    best_training_loss = model.training_loss
    best_test_loss = model.test_loss
    best_error = 2
    best_error_iter = 0
    best_loss_iter = 0

    infos = []

    i = 0
    # for i in range(iter):
    while model.iter < args.alm_epoch or i < iter:
        print("-" * 80)
        # print(f"Iteration {i}: mu = {mu}\n")

        # model.compile('LBFGS')
        # model.train()

        if model.should_stop == 1:
            model.update_model_with_param(model.last_params)
            model.loss_pinn()
            break
        else:
            model.last_params = torch.cat([p.data.view(-1) for p in model.dnn.parameters()])

        u_pred = model.net_u(model.x_u, model.t_u)
        u_pred_lb = model.net_u(model.x_bc_lb, model.t_bc_lb)
        u_pred_ub = model.net_u(model.x_bc_ub, model.t_bc_ub)
        f_pred = model.net_f(model.x_f, model.t_f)

        # a = abs(model.u.detach() - u_pred.detach())  # ** 2
        # b = abs(u_pred_lb.detach() - u_pred_ub.detach())  # ** 2
        # c = abs(f_pred.detach())  # ** 2
        a = u_pred.detach() - model.u.detach()  # ** 2
        b = u_pred_lb.detach() - u_pred_ub.detach()  # ** 2
        c = f_pred.detach()  # ** 2

        # 使用 detach() 确保不影响计算图
        # u_train_tensor = model.u.detach()
        # test = model.lambda_i + model.mu_i * abs(u_train_tensor - u_pred.detach())
        model.lambda_i = model.lambda_i + model.mu_i * a.clone().to(device).requires_grad_()

        # 修改后面的式子
        # u_pred_lb_tensor = u_pred_lb.detach()  # 使用 detach() 确保不影响计算图
        # u_pred_ub_tensor = u_pred_ub.detach()  # 使用 detach() 确保不影响计算图
        model.lambda_b = model.lambda_b + (model.mu_b * b).clone().to(device).requires_grad_()
        # model.lambda_b = model.lambda_b + (model.mu_b * abs(u_pred_lb_tensor - u_pred_ub_tensor)).clone()

        # f_pred_tensor = f_pred.detach()  # 使用 detach() 确保不影响计算图
        # model.lambda_f = model.lambda_f + (model.mu_f * abs(f_pred_tensor)).clone()
        model.lambda_f = model.lambda_f + (model.mu_f * c).clone().to(device).requires_grad_()

        # cons = torch.cat((a.view(-1), b.view(-1), c.view(-1)), dim=0).view(-1, 1).detach()
        # model.lambda_all = model.lambda_all + model.mu_all * cons.clone()

        model.mu_all = model.mu_all * beta
        model.mu_f = model.mu_all
        model.mu_b = model.mu_all
        model.mu_i = model.mu_all

        i = i + 1

        # model.alm_L = model.mu_all * args.alm_L

        if torch.is_grad_enabled():
            model.optimizer.zero_grad()

        if args.refresh_lr == 1:
            model.compile('LBFGS')
        model.train()

        if model.should_stop == 1:
            model.update_model_with_param(model.last_params)
            model.loss_pinn()
            break
        else:
            model.last_params = torch.cat([p.data.view(-1) for p in model.dnn.parameters()])

        u_pred = model.predict(X_star)
        error_u_relative = np.linalg.norm(u_star-u_pred, 2)/np.linalg.norm(u_star, 2)
        print('in iter', i, ' error is', error_u_relative)
        # print('best loss is', [model.best_loss.item(), model.best_loss_f.item(), model.best_loss_b.item(), model.best_loss_u.item()])
        # print('current loss is', [model.current_loss.item(), model.current_loss_f.item(), model.current_loss_b.item(), model.current_loss_u.item()])
        # print('lambda is', torch.mean(model.lambda_f).item(), torch.mean(model.lambda_b).item(), torch.mean(model.lambda_i).item())
        # print('penalty num is', model.mu_f)

        if model.test_loss < best_test_loss and error_u_relative < best_error:
            best_param = torch.cat([p.data.view(-1) for p in model.dnn.parameters()])

        if model.test_loss + 1e-10 < best_test_loss:
            best_loss_iter = i
            best_test_loss = model.test_loss
            best_training_loss = model.training_loss

        if error_u_relative + 1e-6 < best_error:
            best_error_iter = i
            best_error = error_u_relative

        # if i % 10 == 0:
        #     print('!alm loss '+str(i) + ' :', model.training_loss)
        #     print('!pinn loss '+str(i) + ' :', model.test_loss)
        #     print('!relative error '+str(i) + ' :', error_u_relative)

        # info = {
        #     'iter' : i,
        #     'loss_f' : float(model.current_loss_f.item()),
        #     'loss_b' : float(model.current_loss_b.item()),
        #     'loss_i' : float(model.current_loss_u.item()),
        #     'loss' : float(model.current_loss.item()),
        #     'rela_error' : error_u_relative,
        #     'param' : torch.cat([p.data.view(-1) for p in model.dnn.parameters()]).tolist()
        # }
        # infos.append(info)

        if model.should_stop == 1:
            break

    # model.update_model_with_param(best_param)
    # model.loss_pinn()

    print('!best loss iter :', best_loss_iter)
    print('!best error iter :', best_error_iter)
    print('!best test loss :', best_test_loss)
    print('!best training loss :', best_training_loss)
    print('!best error :', best_error)

    return infos

if args.storage == 0:
    model.compile('LBFGS')
    model.train()

    # current_path = 'hpinn_model/alm/'
    # files = os.listdir(current_path)
    # print("文件列表:")
    # for file in files:
    #     print(file)
    #
    # path = args.save_model + '/' + args.hc
    # model_path = f"{path}/{args.system}_u0{args.u0_str}_nu{nu}_beta{beta}_rho{rho}_Nf{args.N_f}_{args.layers}_L{args.L}_source{args.source}_seed{args.seed}_{args.hc}_mu_{args.alm_mu}_iter{args.alm_iter}_item{args.alm_hc}.pt"
    # model = torch.load(model_path, weights_only=False, map_location=torch.device('cpu'))
    # model.dnn.eval()

if args.storage == 1:
    if args.hc == 'none':
        path = args.save_model + '/' + args.hc
        model_path = f"{path}/{args.system}_u0{args.u0_str}_nu{nu}_beta{beta}_rho{rho}_Nf{args.N_f}_{args.layers}_L{args.L}_source{args.source}_seed{args.seed}_{args.hc}_mu_{args.alm_mu}_iter{args.alm_iter}_item{args.alm_hc}.pt"
        model = torch.load(model_path, weights_only=False, map_location=torch.device('cpu'))
        model.dnn.eval()

    elif args.hc == 'alm':
        alm(model, args.alm_mu, args.alm_beta, 0)


        # path = args.save_model + '/' + args.hc
        # csv_file = f"{path}/{args.system}_u0{args.u0_str}_nu{nu}_beta{beta}_rho{rho}_Nf{args.N_f}_{args.layers}_L{args.L}_source{args.source}_seed{args.seed}_{args.hc}_mu_{args.alm_mu}_iter{args.alm_iter}_item{args.alm_hc}_l{args.alm_L}.csv"
        # df = pd.read_csv(csv_file)
        # param = df.iloc[0, -1]
        # result = json.loads(param)
        # final_param = torch.tensor(result)
        # model.update_model_with_param(final_param)
        # model.loss_pinn()
        # print(final_param)

# for test error
print('-----------l-bfgs-----------')
u_pred = model.predict(X_star)

error_u_relative = np.linalg.norm(u_star-u_pred, 2)/np.linalg.norm(u_star, 2)
error_u_abs = np.mean(np.abs(u_star - u_pred))
error_u_linf = np.linalg.norm(u_star - u_pred, np.inf)/np.linalg.norm(u_star, np.inf)

print('!PINN Error u rel: %e' % (error_u_relative))
print('!PINN Error u abs: %e' % (error_u_abs))
print('!PINN Error u linf: %e' % (error_u_linf))
print('!PINN loss: %e' % (model.training_loss))
print('!PINN F loss : %e' % (model.test_loss_f))
print('!PINN B loss : %e' % (model.test_loss_b))
print('!PINN U loss : %e' % (model.test_loss_u))

infos = None
model.hc = args.hc
if args.storage == 0:
    if args.hc == 'alm':
        if finish == 0:
            infos = alm(model, args.alm_mu, args.alm_beta, args.alm_iter)
        path = args.save_model + '/' + args.hc
        graph_path = f"{path}/{args.system}_u0{args.u0_str}_nu{nu}_beta{beta}_rho{rho}_Nf{args.N_f}_{args.layers}_L{args.L}_source{args.source}_seed{args.seed}_{args.hc}_mu_{args.alm_mu}_iter{args.alm_iter}_item{args.alm_hc}"
        model.visualize(graph_path)

        model_path = f"{path}/{args.system}_u0{args.u0_str}_nu{nu}_beta{beta}_rho{rho}_Nf{args.N_f}_{args.layers}_L{args.L}_source{args.source}_seed{args.seed}_{args.hc}_mu_{args.alm_mu}_iter{args.alm_iter}_item{args.alm_hc}.pt"
        torch.save(model, model_path)

    elif args.hc == 'sqp':
        sqp_optim = SQP_Optim(model)
        params = torch.cat([p.data.view(-1) for p in model.dnn.parameters()]).view(-1)

        x_diff_tol = 1e-9
        kkt_tol = 1e-9
        # B0 = jnp.identity(params.shape[0])
        B0 = torch.eye(params.shape[0])
        sqp_maxiter = 20000
        L_m = 10
        hessian_method = "SR1"
        sqp_initial_constr_penalty = 1
        sqp_initial_tr_radius = 1

        x0 = sqp_optim.flatten_params(params)
        grad0 = sqp_optim.grad_objective(x0)
        jac0 = sqp_optim.grads_eq_cons(x0)
        fun0 = sqp_optim.obj(x0)
        constr0 = sqp_optim.eq_cons(x0).squeeze()
        params_list = sqp_optim.equality_constrained_sqp(B0,
                                                         x0, fun0, grad0, constr0,
                                                         jac0,
                                                         sqp_initial_constr_penalty,
                                                         sqp_initial_tr_radius,
                                                         sqp_maxiter, x_diff_tol, kkt_tol, hessian_method)

        params = sqp_optim.unflatten_params(params_list)

if args.storage == 1:
    if args.hc == 'alm':
        alm(model, args.alm_mu, args.alm_beta, 0)
        path = args.save_model + '/' + args.hc
        csv_file = f"{path}/{args.system}_u0{args.u0_str}_nu{nu}_beta{beta}_rho{rho}_Nf{args.N_f}_{args.layers}_L{args.L}_source{args.source}_seed{args.seed}_{args.hc}_mu_{args.alm_mu}_iter{args.alm_iter}_item{args.alm_hc}.csv"
        df = pd.read_csv(csv_file)
        param = df.iloc[-1, -1]
        result = json.loads(param)
        final_param = torch.tensor(result)
        model.update_model_with_param(final_param)
        model.loss_pinn()
        print(final_param)
    elif args.hc == 'none':
        path = args.save_model + '/' + args.hc
        model_path = f"{path}/{args.system}_u0{args.u0_str}_nu{nu}_beta{beta}_rho{rho}_Nf{args.N_f}_{args.layers}_L{args.L}_source{args.source}_seed{args.seed}_{args.hc}_mu_{args.alm_mu}_iter{args.alm_iter}_item{args.alm_hc}.pt"
        model = torch.load(model_path, weights_only=False, map_location=torch.device('cpu'))
        model.dnn.eval()

print('-----------',model.hc, '-----------')


end_tmp = time.time_ns()

model.hc = 'none'

metrics = {}

# for test error
u_pred = model.predict(X_star)

error_u_relative = np.linalg.norm(u_star-u_pred, 2)/np.linalg.norm(u_star, 2)
error_u_abs = np.mean(np.abs(u_star - u_pred))
error_u_linf = np.linalg.norm(u_star - u_pred, np.inf)/np.linalg.norm(u_star, np.inf)

print('!Error u rel: %e' % (error_u_relative))
print('!Error u abs: %e' % (error_u_abs))
print('!Error u linf: %e' % (error_u_linf))
print('!ALM loss: %e' % (model.training_loss))
print('!ALM PINN loss: %e' % (model.test_loss))
print('!F loss : %e' % (model.test_loss_f))
print('!B loss : %e' % (model.test_loss_b))
print('!U loss : %e' % (model.test_loss_u))
print('!Total cost : %e' % ((end_tmp - bet_tmp) / 1e9))


# visualization
if args.visualize and args.storage == 0:
    path = args.save_model
    if not os.path.exists(path):
        os.makedirs(path)

    u_pred = u_pred.reshape(len(t), len(x))
    exact_u(Exact, x, t, nu, beta, rho, orig_layers, args.N_f, args.L, args.source, args.u0_str, args.system, path=path)
    u_diff(Exact, u_pred, x, t, nu, beta, rho, args.seed, orig_layers, args.N_f, args.L, args.source, args.lr, args.u0_str, args.system, path=path)
    u_predict(u_vals, u_pred, x, t, nu, beta, rho, args.seed, orig_layers, args.N_f, args.L, args.source, args.lr, args.u0_str, args.system, path=path)

if args.save_model and args.storage == 0: # whether or not to save the model
    path = args.save_model + '/' + args.hc
    if not os.path.exists(path):
        os.makedirs(path)
    model_path = f"{path}/{args.system}_u0{args.u0_str}_nu{nu}_beta{beta}_rho{rho}_Nf{args.N_f}_{args.layers}_L{args.L}_source{args.source}_seed{args.seed}_{args.hc}_mu_{args.alm_mu}_iter{args.alm_iter}_item{args.alm_hc}.pt"
    print(model_path)
    torch.save(model, model_path)

    state = {
        'acc': error_u_relative,
        'loss': model.soft_constraint_loss(),
        'epoch': model.iter,
        'state_dict': model.dnn.state_dict(),
        'lambda_f': model.lambda_f,
        'lambda_b': model.lambda_b,
        'lambda_u': model.lambda_i,
        'penalty_number': model.mu_all
    }
    opt_state = {
        'optimizer': model.optimizer.state_dict()
    }
    save_folder = args.save_model+'/beta'+str(args.beta)+'_nf'+str(args.N_f)
    if os.path.exists(save_folder) == false:
        os.makedirs(save_folder)
    print('model_file :', save_folder + '/model_' + args.hc + '_' +str(args.beta)+'_'+str(args.N_f) + '_'+str(args.seed) + '.t7')
    torch.save(state, save_folder + '/model_' + args.hc + '_' +str(args.beta)+'_'+str(args.N_f) + '_'+str(args.seed) + '.t7')
    torch.save(opt_state, save_folder + '/opt_state_' + args.hc + '_' +str(args.beta)+'_'+str(args.N_f) + '_'+str(args.seed) + '.t7')

    # if infos is not None:
    #     df = pd.DataFrame(infos)
    #     csv_file = f"{path}/{args.system}_u0{args.u0_str}_nu{nu}_beta{beta}_rho{rho}_Nf{args.N_f}_{args.layers}_L{args.L}_source{args.source}_seed{args.seed}_{args.hc}_mu_{args.alm_mu}_iter{args.alm_iter}_item{args.alm_hc}.csv"
    #     print(csv_file)
    #     df.to_csv(csv_file, index=False)

# hessian
if args.hc == 'none':
    loss_func_list = [soft_constraint_loss, soft_constraint_loss_f, soft_constraint_loss_b, soft_constraint_loss_u]
elif args.hc == 'alm':
    loss_func_list = [soft_constraint_loss, lagrangian_loss, hard_constraint_loss, target_loss, soft_constraint_loss_f, soft_constraint_loss_b, soft_constraint_loss_u]

for loss_func in loss_func_list:
    hessian_comp = hessian(model, loss_func, (x, t), device=args.cuda_id)

    top_eigenvalue, _, _ = hessian_comp.eigenvalues(top_n=1)
    trace = hessian_comp.trace()

    print('!hessian top eigenvalue ' + loss_func.__name__ + ' :', top_eigenvalue[0])
    print('!hessian trace ' + loss_func.__name__ + ' :', trace)


# cka & mc
if args.seed_num == args.seed + 1:
    # for CKA similarity
    model_list = []
    path = args.save_model + '/' + args.hc
    for seed in range(args.seed_num):
        model_path = f"{path}/{args.system}_u0{args.u0_str}_nu{nu}_beta{beta}_rho{rho}_Nf{args.N_f}_{args.layers}_L{args.L}_source{args.source}_seed{seed}_{args.hc}_mu_{args.alm_mu}_iter{args.alm_iter}_item{args.alm_hc}.pt"
        model = torch.load(model_path, weights_only=False)
        model.dnn.eval()
        if torch.is_grad_enabled():
            model.optimizer.zero_grad()
        model_list.append(copy.deepcopy(model))

    # calculate the CKA similarity
    linear_cka_matrix = np.zeros((args.seed_num, args.seed_num))
    count_cka = 0
    sum_cka = 0
    for i in range(args.seed_num):
        for j in range(args.seed_num):
            if j <= i:
                linear_cka_matrix[i, j] = 0
            else:
                count_cka = count_cka + 1
                model0 = model_list[i]
                model1 = model_list[j]

                X = model0.predict(X_star)
                Y = model1.predict(X_star)

                X = torch.tensor(X).float().to(device)
                Y = torch.tensor(Y).float().to(device)

                np_cka = CKA()
                cka_res = np_cka.linear_CKA(X, Y)
                linear_cka_matrix[i, j] = cka_res
                sum_cka = sum_cka + cka_res

    print('!cka :', (sum_cka / count_cka).item())
    print('cka matrix :', linear_cka_matrix)

    # calculate the LMC
    if args.hc == 'alm':
        loss_func_list = [soft_constraint_loss, target_loss, soft_constraint_loss_f, soft_constraint_loss_b, soft_constraint_loss_u]
    for loss_func in loss_func_list:
        lmc_matrix = {}
        sum_mc = 0
        count_mc = 0
        for i in range(len(model_list)):
            lmc_matrix[i] = {}
            for j in range(len(model_list)):
                lmc_matrix[i][j] = {}

                model1 = model_list[i].dnn.state_dict()
                model2 = model_list[j].dnn.state_dict()
                new_state_dict = OrderedDict()

                error_list = []
                loss_list = []
                for alpha in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
                    for key in model1.keys():
                        if key in model2:
                            new_state_dict[key] = alpha * model1[key] + (1 - alpha) * model2[key]
                        else:
                            raise ValueError(f"Key '{key}' not found in model2")

                    # model = PINN(in_dim=2, hidden_dim=args.num_neurons, out_dim=1, num_layer=args.num_layers).to(device)
                    model.dnn.load_state_dict(new_state_dict)
                    model.dnn.eval()

                    loss = loss_func(model)
                    loss_list.append(loss.item())

                    u_pred = model.predict(X_star)
                    error_u_relative = np.linalg.norm(u_star - u_pred, 2) / np.linalg.norm(u_star, 2)
                    error_list.append(error_u_relative)

                lmc_matrix[i][j]['loss'] = loss_list
                lmc_matrix[i][j]['error'] = error_list

        mc = np.zeros((len(model_list), len(model_list)))

        for i in range(len(model_list)):
            for j in range(len(model_list)):
                if j <= i:
                    mc[i][j] = 0

                else:
                    loss_list = lmc_matrix[i][j]['loss']  # loss list alpha from 0 to 1

                    L_theta = loss_list[-1]  # alpha=1.0
                    L_theta_prime = loss_list[0]  # alpha=0.0

                    mid_losses = np.array(loss_list)
                    midpoint = 0.5 * (L_theta + L_theta_prime)

                    deviations = np.abs(midpoint - mid_losses)
                    t_star_idx = np.argmax(deviations)
                    L_gamma_t_star = mid_losses[t_star_idx]

                    mc_val = midpoint - L_gamma_t_star
                    mc[i][j] = mc_val

                    sum_mc += mc_val
                    count_mc += 1

        print('!mc ' + loss_func.__name__ + ' :', (sum_mc / count_mc))
        print("The mc matrix is:")
        print(mc)