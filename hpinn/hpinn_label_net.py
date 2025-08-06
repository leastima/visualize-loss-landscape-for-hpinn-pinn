import torch
import torch.nn as nn
from torch.nn import functional as F
from collections import OrderedDict
from collections import deque
import numpy as np
from torch.nn.functional import dropout

from choose_optimizer import *
import matplotlib.pyplot as plt


def generator_to_tensor(param_generator):
    """ 将生成器转换为张量 """
    # 将生成器中的每个参数转换为一维张量并连接
    return torch.cat([p.data.view(-1) for p in param_generator])

# CUDA support
# if torch.cuda.is_available():
#     device = torch.device('cuda')
# # elif torch.mps.is_available():
# #     device = torch.device('mps')
# else:
#     device = torch.device('cpu')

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

# the deep neural network
class DNN(torch.nn.Module):
    def __init__(self, layers, activation, use_batch_norm=False, use_instance_norm=False, dropout = 0):
        super(DNN, self).__init__()

        # parameters
        self.depth = len(layers) - 1

        if activation == 'identity':
            self.activation = torch.nn.Identity
        elif activation == 'tanh':
            self.activation = torch.nn.Tanh
        elif activation == 'relu':
            self.activation = torch.nn.ReLU
        elif activation == 'gelu':
            self.activation = torch.nn.GELU
        elif activation == 'sin':
            self.activation = Sine
        self.use_batch_norm = use_batch_norm
        self.use_instance_norm = use_instance_norm

        layer_list = list()
        for i in range(self.depth - 1):
            layer_list.append(
                ('layer_%d' % i, torch.nn.Linear(layers[i], layers[i+1], dtype=torch.float32))
            )

            if self.use_batch_norm:
                layer_list.append(('batchnorm_%d' % i, torch.nn.BatchNorm1d(num_features=layers[i+1], dtype=torch.float32)))
            if self.use_instance_norm:
                layer_list.append(('instancenorm_%d' % i, torch.nn.InstanceNorm1d(num_features=layers[i+1], dtype=torch.float32)))

            layer_list.append(('activation_%d' % i, self.activation()))

            # 添加 Dropout 层
            if dropout > 0.0:
                layer_list.append(('dropout_%d' % i, torch.nn.Dropout(p=dropout)))

        layer_list.append(
            ('layer_%d' % (self.depth - 1), torch.nn.Linear(layers[-2], layers[-1], dtype=torch.float32))
        )
        layerDict = OrderedDict(layer_list)

        # deploy layers
        self.layers = torch.nn.Sequential(layerDict)

    def forward(self, x):
        out = self.layers(x)
        # input = feature_transform(x)
        # out = self.layers(input)
        return out

class PhysicsInformedNN_pbc():
    """PINNs (convection/diffusion/reaction) for periodic boundary conditions."""
    def __init__(self, system, X_u_train, u_train, X_f_train, bc_lb, bc_ub, x_all, labels_all, layers, G, nu, beta, rho, optimizer_name, lr,
        net, X_d_train, labels, L=1, activation='tanh', loss_style='mean', hc = 'none', record = False, alm_hc = 'fbi', alm_L = 1, cuda_id = 'cuda',
                 regularization='none', dropout=0, regu_weight=0):

        if torch.cuda.is_available():
            device = torch.device(cuda_id)
        else:
            device = torch.device('cpu')
        self.device = device

        self.system = system

        self.x_u = torch.tensor(X_u_train[:, 0:1], requires_grad=True).float().to(device)
        self.t_u = torch.tensor(X_u_train[:, 1:2], requires_grad=True).float().to(device)
        self.x_f = torch.tensor(X_f_train[:, 0:1], requires_grad=True).float().to(device)
        self.t_f = torch.tensor(X_f_train[:, 1:2], requires_grad=True).float().to(device)
        if X_d_train is not None:
            self.x_d = torch.tensor(X_d_train[:, 0:1], requires_grad=True).float().to(device)
            self.t_d = torch.tensor(X_d_train[:, 1:2], requires_grad=True).float().to(device)
        else:
            self.x_d = None
            self.t_d = None
        if X_d_train is not None:
            self.x_d_train = torch.tensor(X_d_train, requires_grad=True).float().to(device)
        else:
            self.x_d_train = None
        self.x_bc_lb = torch.tensor(bc_lb[:, 0:1], requires_grad=True).float().to(device)
        self.t_bc_lb = torch.tensor(bc_lb[:, 1:2], requires_grad=True).float().to(device)
        self.x_bc_ub = torch.tensor(bc_ub[:, 0:1], requires_grad=True).float().to(device)
        self.t_bc_ub = torch.tensor(bc_ub[:, 1:2], requires_grad=True).float().to(device)
        if labels is not None:
            self.labels = torch.tensor(labels, requires_grad=True).float().to(device)
        else:
            self.labels = None
        self.x_all = x_all
        self.labels_all = labels_all
        self.net = net

        self.hc = hc
        self.alm_hc = alm_hc
        self.alm_L = alm_L

        # alm
        # self.lambda_all = torch.tensor(
        #     np.zeros(((len(self.x_f) + len(self.x_bc_lb) + len(self.x_u)), 1))).float().to(device)
        self.lambda_f = torch.tensor(np.zeros((len(self.x_f), 1))).float().to(device)
        self.lambda_b = torch.tensor(np.zeros((len(self.x_bc_lb), 1))).float().to(device)
        self.lambda_i = torch.tensor(np.zeros((len(self.x_u), 1))).float().to(device)
        self.mu_all = 2

        # sqp
        self.lambda_k_f = torch.tensor(np.ones((len(self.x_f), 1))).float().to(device)
        self.lambda_k_b = torch.tensor(np.ones((len(self.x_bc_lb), 1))).float().to(device)
        self.lambda_k_i = torch.tensor(np.ones((len(self.x_u), 1))).float().to(device)

        self.delta_k_f = torch.tensor(np.zeros((len(self.x_f), 1))).float().to(device)
        self.delta_k_b = torch.tensor(np.zeros((len(self.x_bc_lb), 1))).float().to(device)
        self.delta_k_i = torch.tensor(np.zeros((len(self.x_u), 1))).float().to(device)
        self.delta_k = 0.2

        if self.net == 'DNN':
            self.dnn = DNN(layers, activation, dropout=dropout).to(device)
        else: # "pretrained" can be included in model path
            # the dnn is within the PINNs class
            self.dnn = torch.load(net, weights_only=False).dnn

        self.u = torch.tensor(u_train, requires_grad=True).float().to(device)
        self.layers = layers
        self.nu = nu
        self.beta = beta
        self.rho = rho

        self.G = torch.tensor(G, requires_grad=True).float().to(device)
        self.G = self.G.reshape(-1, 1)

        self.L = L

        self.lr = lr
        self.optimizer_name = optimizer_name

        self.optimizer = choose_optimizer(self.optimizer_name, self.dnn.parameters(), self.lr)
        self.loss_style = loss_style

        self.iter = 0
        self.best_error_iter = 0
        self.best_loss_iter = 0

        self.best_loss = 999
        self.best_loss_f = 999
        self.best_loss_b = 999
        self.best_loss_u = 999

        self.current_loss = 999
        self.current_loss_b = 999
        self.current_loss_f = 999
        self.current_loss_u = 999

        self.record = record
        max_length = 5
        self.param_history = deque(maxlen=max_length)
        self.lagrangian_history = deque(maxlen=max_length)

        self.num_parameters = sum(p.numel() for p in self.dnn.parameters())
        self.H_k = torch.eye(self.num_parameters).to(device)

        self.eta_upper = 0.5
        self.eta_lower = 0.1
        self.update_rho = 1.001

        self.should_stop = 0
        self.last_params = None

        self.max_error = 0

        self.training_loss = 0
        self.test_loss = 0
        self.test_loss_f = 0
        self.test_loss_b = 0
        self.test_loss_u = 0

        self.regularization = regularization
        self.dropout = dropout
        self.regu_weight = regu_weight

        # 初始化训练损失和目标列表
        self.training_loss_list = []
        self.training_obj_list = []
        self.training_lag_list = []
        self.training_cons_list = []

        # 初始化测试损失列表
        self.test_loss_list = []
        self.test_lossf_list = []
        self.test_lossb_list = []
        self.test_lossu_list = []

        # 初始化误差列表
        self.rel_error_list = []
        self.abs_error_list = []

    def net_u(self, x, t, params=None):
        """The standard DNN that takes (x,t) --> u."""
        # if params is None:
        #     params = torch.cat([p.data.view(-1) for p in self.dnn.parameters()]).view(-1)
        u = self.dnn(torch.cat([x, t], dim=1))
        return u

    def net_f(self, x, t):
        """ Autograd for calculating the residual for different systems."""
        u = self.net_u(x, t)

        u_t = torch.autograd.grad(
            u, t,
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
        )[0]
        u_x = torch.autograd.grad(
            u, x,
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
        )[0]

        u_xx = torch.autograd.grad(
            u_x, x,
            grad_outputs=torch.ones_like(u_x),
            retain_graph=True,
            create_graph=True
            )[0]

        if 'convection' in self.system or 'diffusion' in self.system:
            f = u_t - self.nu*u_xx + self.beta*u_x - self.G
        elif 'rd' in self.system:
            f = u_t - self.nu*u_xx - self.rho*u + self.rho*u**2
        elif 'reaction' in self.system:
            f = u_t - self.rho*u + self.rho*u**2
        return f

    def net_b_derivatives(self, u_lb, u_ub, x_bc_lb, x_bc_ub):
        """For taking BC derivatives."""

        u_lb_x = torch.autograd.grad(
            u_lb, x_bc_lb,
            grad_outputs=torch.ones_like(u_lb),
            retain_graph=True,
            create_graph=True
            )[0]

        u_ub_x = torch.autograd.grad(
            u_ub, x_bc_ub,
            grad_outputs=torch.ones_like(u_ub),
            retain_graph=True,
            create_graph=True
            )[0]

        return u_lb_x, u_ub_x

    def loss_pinn(self, verbose=True):
        """ Loss function. """
        if torch.is_grad_enabled():
            self.optimizer.zero_grad()

        current_params = torch.cat([p.data.view(-1) for p in self.dnn.parameters()])
        if torch.isnan(current_params).any() or torch.isinf(current_params).any():
            self.should_stop = 1
            return torch.tensor(0)

        u_pred = self.net_u(self.x_u, self.t_u)
        u_pred_lb = self.net_u(self.x_bc_lb, self.t_bc_lb)
        u_pred_ub = self.net_u(self.x_bc_ub, self.t_bc_ub)
        if self.nu != 0:
            u_pred_lb_x, u_pred_ub_x = self.net_b_derivatives(u_pred_lb, u_pred_ub, self.x_bc_lb, self.x_bc_ub)
        f_pred = self.net_f(self.x_f, self.t_f)
        loss_d = torch.tensor(0)

        loss = torch.tensor(0.0).float().to(self.device)
        obj = torch.tensor(0.0).float().to(self.device)
        cons = torch.tensor(0.0).float().to(self.device)

        if self.hc == 'none':
        # if 1:
            if self.loss_style == 'mean':
                loss_u = torch.mean((self.u - u_pred) ** 2)
                loss_b = torch.mean((u_pred_lb - u_pred_ub) ** 2)
                if self.nu != 0:
                    loss_b += torch.mean((u_pred_lb_x - u_pred_ub_x) ** 2)
                loss_f = torch.mean(f_pred ** 2)
            elif self.loss_style == 'sum':
                loss_u = torch.sum((self.u - u_pred) ** 2)
                loss_b = torch.sum((u_pred_lb - u_pred_ub) ** 2)
                if self.nu != 0:
                    loss_b += torch.sum((u_pred_lb_x - u_pred_ub_x) ** 2)
                loss_f = torch.sum(f_pred ** 2)

            if self.labels is None or self.x_d.size(0) == 0:
                loss_d = torch.tensor(0)
            else:
                u_d = self.net_u(self.x_d, self.t_d)
                N = u_d.size(0)  # 样本数量
                loss_d = (1 / N) * torch.norm(u_d - self.labels, p=2) ** 2
            loss = loss_u + loss_b + self.L * loss_f + loss_d
            # a = u_pred - self.u  # ** 2
            # b = u_pred_lb - u_pred_ub  # ** 2
            # c = f_pred  # ** 2

            # cons = torch.cat((a.view(-1), b.view(-1), c.view(-1)), dim=0).view(-1, 1)
            # l2_norm_square = torch.norm(cons, p=2) ** 2
            # loss = l2_norm_square + loss_d
            if loss < self.best_loss:
                self.best_loss = loss
                self.best_loss_b = loss_b
                self.best_loss_f = loss_f
                self.best_loss_u = loss_u
            self.current_loss = loss_u + loss_b + loss_f + loss_d
            self.current_loss_b = loss_b
            self.current_loss_f = loss_f
            self.current_loss_u = loss_u
        elif self.hc == 'alm':
            # print('self.lambda_f : ', torch.mean(self.lambda_f), 'self.lambda_b : ', torch.mean(self.lambda_b), 'self.lambda_i : ', torch.mean(self.lambda_i))
            # a = abs(self.u - u_pred)# ** 2
            # b = abs(u_pred_lb - u_pred_ub)# ** 2
            # c = abs(f_pred)# ** 2
            a = u_pred - self.u  # ** 2
            b = u_pred_lb - u_pred_ub  # ** 2
            c = f_pred  # ** 2

            # loss = (dot_product \
            #         + 0.5 * self.mu_all * torch.mean(cons ** 2))

            if self.loss_style == 'mean':
                if 'i' in self.alm_hc:
                    cons += torch.mean(self.lambda_i * a) + 0.5 * self.mu_all * torch.mean(a ** 2)
                else:
                    obj += self.alm_L * torch.mean(a ** 2)
                if 'b' in self.alm_hc:
                    cons += torch.mean(self.lambda_b * b) + 0.5 * self.mu_all * torch.mean(b ** 2)
                else:
                    obj += self.alm_L * torch.mean(b ** 2)
                if 'f' in self.alm_hc:
                    cons += torch.mean(self.lambda_f * c) + 0.5 * self.mu_all * torch.mean(c ** 2)
                else:
                    obj += self.alm_L * torch.mean(c ** 2)
                loss = obj + cons
            elif self.loss_style == 'sum':
                # cons = torch.cat((a.view(-1), b.view(-1), c.view(-1)), dim=0).view(-1, 1)
                # dot_product = self.lambda_all.T @ cons
                # l2_norm_square = torch.norm(cons, p=2) ** 2
                # loss = dot_product + 0.5 * self.mu_all * l2_norm_square

                if 'i' in self.alm_hc:
                    cons += torch.sum(self.lambda_i * a) + 0.5 * self.mu_all * torch.sum(a ** 2)
                else:
                    obj +=  self.alm_L * torch.sum(a ** 2)
                if 'b' in self.alm_hc:
                    cons += torch.sum(self.lambda_b * b) + 0.5 * self.mu_all * torch.sum(b ** 2)
                else:
                    obj += self.alm_L * torch.sum(b ** 2)
                if 'f' in self.alm_hc:
                    cons += torch.sum(self.lambda_f * c) + 0.5 * self.mu_all * torch.sum(c ** 2)
                else:
                    obj += self.alm_L * torch.sum(c ** 2)
                loss = obj + cons
                # # print('loss :', loss.item(), ' loss_1 :', loss_1.item())
                # loss = loss.reshape(loss_1.shape)
                # self.max_error = max(self.max_error, abs(loss.item() - loss_1.item()))
            # loss_d = torch.tensor(0)
            # if self.labels is not None and self.x_d.size(0) > 0:
            #     u_d = self.net_u(self.x_d, self.t_d)
            #     N = u_d.size(0)  # 样本数量
            #     if N > 0:
            #         loss_d = (1 / N) * torch.norm(u_d - self.labels, p=2) ** 2
            #         loss = loss + loss_d

            loss_u = torch.mean((self.u - u_pred) ** 2)
            loss_b = torch.mean((u_pred_lb - u_pred_ub) ** 2)
            loss_f = torch.mean(f_pred ** 2)
            # self.current_loss = loss_u + loss_b + loss_f + loss_d
            # self.current_loss_b = loss_b
            # self.current_loss_f = loss_f
            # self.current_loss_u = loss_u

        if loss.requires_grad:
            loss.backward(retain_graph=True)

        grad_norm = 0
        for p in self.dnn.parameters():
            param_norm = p.grad.detach().data.norm(2)
            grad_norm += param_norm.item() ** 2
        grad_norm = grad_norm ** 0.5

        if verbose:
            if self.iter % 10000 == 0:
                print(
                    'epoch %d, gradient: %.5e, loss: %.5e, loss_u: %.5e, loss_b: %.5e, loss_f: %.5e, loss_d: %.5e' % (self.iter, grad_norm, loss.item(), loss_u.item(), loss_b.item(), loss_f.item(), loss_d.item())
                )

            self.test_loss = (loss_f + loss_b + loss_u).item()
            self.test_loss_f = loss_f.item()
            self.test_loss_b = loss_b.item()
            self.test_loss_u = loss_u.item()
            self.training_loss = loss.item()

            if self.iter % 1000 == 0:
                if self.hc == 'alm':
                    self.training_loss_list.append(self.training_loss)
                    self.training_obj_list.append(obj.item())
                    self.training_cons_list.append(cons.item())

                    self.test_loss_list.append(self.test_loss)
                    self.test_lossf_list.append(self.test_loss_f)
                    self.test_lossb_list.append(self.test_loss_b)
                    self.test_lossu_list.append(self.test_loss_u)

                    rel_error, abs_error = self.evaluate()
                    self.rel_error_list.append(rel_error)
                    self.abs_error_list.append(abs_error)

                    self.dnn.train()

            self.iter += 1
            # if self.hc == 'alm':
            #     if self.iter % 100 == 0:
            #         print(
            #         'epoch %d, gradient: %.5e, loss: %.5e' % (
            #             self.iter, grad_norm, loss.item())
            # )

        if self.hc == 'alm' and self.regularization == 'l2':
            # 计算 L2 正则化项
            l2_lambda = self.regu_weight  # 设置 L2 正则化的超参数
            l2_norm = sum(p.pow(2.0).sum() for p in self.dnn.parameters())
            loss += l2_lambda * l2_norm

        return loss

    def compile(self, optimizer_name = 'LBFGS', lr=1, epoch=20000):
        self.lr = lr
        self.optimizer_name = optimizer_name
        self.optimizer = choose_optimizer(self.optimizer_name, self.dnn.parameters(), self.lr)

    def train(self):
        self.dnn.train()
        self.optimizer.step(self.loss_pinn)

    def predict(self, X):
        x = torch.tensor(X[:, 0:1], requires_grad=True).float().to(self.device)
        t = torch.tensor(X[:, 1:2], requires_grad=True).float().to(self.device)

        self.dnn.eval()
        u = self.net_u(x, t)
        u = u.detach().cpu().numpy()

        return u

    def evaluate(self):
        self.dnn.eval()
        u_pred = self.predict(self.x_all)
        error_u_relative = np.linalg.norm(self.labels_all - u_pred, 2) / np.linalg.norm(self.labels_all, 2)
        error_u_abs = np.mean(np.abs(self.labels_all - u_pred))

        return error_u_relative, error_u_abs

    def evaluate_loss(self):
        self.dnn.eval()
        soft_constraint_loss = self.soft_constraint_loss()
        soft_constraint_loss_f = self.soft_constraint_loss_f()
        soft_constraint_loss_b = self.soft_constraint_loss_b()
        soft_constraint_loss_u = self.soft_constraint_loss_u()
        hard_constraint_loss = self.hard_constraint_loss()
        lagrangian_loss = self.lagrangian_loss()

        return soft_constraint_loss, soft_constraint_loss_f, soft_constraint_loss_b, soft_constraint_loss_u, \
            hard_constraint_loss, lagrangian_loss

    def update_model_with_param(self, new_flat_params):
        params = list(self.dnn.parameters())
        param_shapes = [p.shape for p in params]

        start = 0
        for p, shape in zip(params, param_shapes):
            numel = p.numel()
            p.data.copy_(new_flat_params[start:start + numel].view(shape))
            start += numel

        self.loss_pinn()

    def plot_and_save(self, list_data, title, xlabel, ylabel, filename):
        """
        绘制折线图并保存为文件。

        :param list_data: 要绘制的列表
        :param title: 图表标题
        :param xlabel: X轴标签
        :param ylabel: Y轴标签
        :param filename: 保存的文件名
        """
        x_values = [i * 1000 for i in range(len(list_data))]
        plt.figure(figsize=(10, 6))
        plt.plot(x_values, list_data, marker='o')
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.grid(True)
        plt.savefig(filename)
        plt.close()  # 关闭当前图以释放内存

    def plot_training_data(self, training_loss_list, training_obj_list, training_cons_list, graph_path):
        """ 绘制训练数据的损失、目标和约束 """
        plt.figure(figsize=(10, 6))
        plt.plot([i * 1000 for i in range(len(training_loss_list))], training_loss_list, label='Training Loss',
                 marker='o')
        plt.plot([i * 1000 for i in range(len(training_obj_list))], training_obj_list, label='Training Objective',
                 marker='o')
        plt.plot([i * 1000 for i in range(len(training_cons_list))], training_cons_list, label='Training Constraints',
                 marker='o')
        plt.title('Training Loss, Objective and Constraints')
        plt.xlabel('Iterations')
        plt.ylabel('Values')
        plt.legend()
        plt.grid(True)
        plt.savefig(graph_path + '_training_data_plot.png')
        plt.close()

    def plot_test_data(self, test_loss_list, test_lossf_list, test_lossb_list, test_lossu_list, graph_path):
        """ 绘制测试数据的损失 """
        plt.figure(figsize=(10, 6))
        plt.plot([i * 1000 for i in range(len(test_loss_list))], test_loss_list, label='Test Loss', marker='o')
        plt.plot([i * 1000 for i in range(len(test_lossf_list))], test_lossf_list, label='Test Loss Function',
                 marker='o')
        plt.plot([i * 1000 for i in range(len(test_lossb_list))], test_lossb_list, label='Test Loss Boundary',
                 marker='o')
        plt.plot([i * 1000 for i in range(len(test_lossu_list))], test_lossu_list, label='Test Loss Initial',
                 marker='o')
        plt.title('Test Loss Data')
        plt.xlabel('Iterations')
        plt.ylabel('Values')
        plt.legend()
        plt.grid(True)
        plt.savefig(graph_path + '_test_data_plot.png')
        plt.close()

    def plot_error_data(self, rel_error_list, abs_error_list, graph_path):
        """ 绘制相对误差和绝对误差 """
        plt.figure(figsize=(10, 6))
        plt.plot([i * 1000 for i in range(len(rel_error_list))], rel_error_list, label='Relative Error', marker='o')
        plt.plot([i * 1000 for i in range(len(abs_error_list))], abs_error_list, label='Absolute Error', marker='o')
        plt.title('Error Data')
        plt.xlabel('Iterations')
        plt.ylabel('Error Values')
        plt.legend()
        plt.grid(True)
        plt.savefig(graph_path + '_error_data_plot.png')
        plt.close()

    def plot_log_error_data(self, rel_error_list, graph_path):
        """ 绘制相对误差和绝对误差 """
        plt.figure(figsize=(10, 6))
        plt.plot([i * 1000 for i in range(len(rel_error_list))], [np.log(i) for i in rel_error_list], label='Relative Error', marker='o')
        plt.title('Log Error Scale')
        plt.xlabel('Iterations')
        plt.ylabel('Log Error Values')
        plt.legend()
        plt.grid(True)
        plt.savefig(graph_path + '_error_data_log_plot.png')
        plt.close()

    def plot_log_loss_data(self, test_loss_list, graph_path):
        """ 绘制相对误差和绝对误差 """
        plt.figure(figsize=(10, 6))
        plt.plot([i * 1000 for i in range(len(test_loss_list))], [np.log(i) for i in test_loss_list], label='Test Objective Loss', marker='o')
        plt.title('Log PINN Loss Scale')
        plt.xlabel('Iterations')
        plt.ylabel('Log PINN Loss Values')
        plt.legend()
        plt.grid(True)
        plt.savefig(graph_path + '_loss_data_log_plot.png')
        plt.close()

    def plot_log_lag_data(self, test_loss_list, graph_path):
        """ 绘制相对误差和绝对误差 """
        plt.figure(figsize=(10, 6))
        plt.plot([i * 1000 for i in range(len(test_loss_list))], [np.log(i) for i in test_loss_list], label='Training Lagrangian', marker='o')
        plt.title('Log Lagrangian Scale')
        plt.xlabel('Iterations')
        plt.ylabel('Log Lagrangian Values')
        plt.legend()
        plt.grid(True)
        plt.savefig(graph_path + '_lag_data_log_plot.png')
        plt.close()

    def visualize(self, graph_path):
        pass
        # self.plot_training_data(self.training_loss_list, self.training_obj_list, self.training_cons_list, graph_path)
        # self.plot_test_data(self.test_loss_list, self.test_lossf_list, self.test_lossb_list, self.test_lossu_list, graph_path)
        # self.plot_error_data(self.rel_error_list, self.abs_error_list, graph_path)
        # self.plot_log_error_data(self.rel_error_list, graph_path)
        # self.plot_log_loss_data(self.test_loss_list, graph_path)


    def soft_constraint_loss(self):
        if torch.is_grad_enabled():
            self.optimizer.zero_grad()

        u_pred = self.net_u(self.x_u, self.t_u)
        u_pred_lb = self.net_u(self.x_bc_lb, self.t_bc_lb)
        u_pred_ub = self.net_u(self.x_bc_ub, self.t_bc_ub)
        if self.nu != 0:
            u_pred_lb_x, u_pred_ub_x = self.net_b_derivatives(u_pred_lb, u_pred_ub, self.x_bc_lb, self.x_bc_ub)
        f_pred = self.net_f(self.x_f, self.t_f)

        loss_u = torch.mean((self.u - u_pred) ** 2)
        loss_b = torch.mean((u_pred_lb - u_pred_ub) ** 2)
        if self.nu != 0:
            loss_b += torch.mean((u_pred_lb_x - u_pred_ub_x) ** 2)
        loss_f = torch.mean(f_pred ** 2)

        loss = loss_u + loss_b + loss_f
        return loss

    def hard_constraint_loss(self):
        if torch.is_grad_enabled():
            self.optimizer.zero_grad()

        u_pred = self.net_u(self.x_u, self.t_u)
        u_pred_lb = self.net_u(self.x_bc_lb, self.t_bc_lb)
        u_pred_ub = self.net_u(self.x_bc_ub, self.t_bc_ub)
        f_pred = self.net_f(self.x_f, self.t_f)

        loss = torch.tensor(0.0).float().to(self.device)
        obj = torch.tensor(0.0).float().to(self.device)
        cons = torch.tensor(0.0).float().to(self.device)

        a = u_pred - self.u  # ** 2
        b = u_pred_lb - u_pred_ub  # ** 2
        c = f_pred  # ** 2

        if self.loss_style == 'mean':
            if 'i' in self.alm_hc:
                cons += torch.mean(self.lambda_i * a) + 0.5 * self.mu_all * torch.mean(a ** 2)
            else:
                obj += self.alm_L * torch.mean(a ** 2)
            if 'b' in self.alm_hc:
                cons += torch.mean(self.lambda_b * b) + 0.5 * self.mu_all * torch.mean(b ** 2)
            else:
                obj += self.alm_L * torch.mean(b ** 2)
            if 'f' in self.alm_hc:
                cons += torch.mean(self.lambda_f * c) + 0.5 * self.mu_all * torch.mean(c ** 2)
            else:
                obj += self.alm_L * torch.mean(c ** 2)
            loss = obj + cons

        return loss

    def lagrangian_loss(self):
        if torch.is_grad_enabled():
            self.optimizer.zero_grad()

        u_pred = self.net_u(self.x_u, self.t_u)
        u_pred_lb = self.net_u(self.x_bc_lb, self.t_bc_lb)
        u_pred_ub = self.net_u(self.x_bc_ub, self.t_bc_ub)
        f_pred = self.net_f(self.x_f, self.t_f)

        loss = torch.tensor(0.0).float().to(self.device)
        obj = torch.tensor(0.0).float().to(self.device)
        cons = torch.tensor(0.0).float().to(self.device)

        a = u_pred - self.u  # ** 2
        b = u_pred_lb - u_pred_ub  # ** 2
        c = f_pred  # ** 2

        loss_u = torch.mean((self.u - u_pred) ** 2)
        loss_b = torch.mean((u_pred_lb - u_pred_ub) ** 2)
        loss_f = torch.mean(f_pred ** 2)

        if self.loss_style == 'mean':
            if 'i' in self.alm_hc:
                cons += torch.mean(self.lambda_i * a)
            else:
                obj += self.alm_L * torch.mean(a ** 2)
            if 'b' in self.alm_hc:
                cons += torch.mean(self.lambda_b * b)
            else:
                obj += self.alm_L * torch.mean(b ** 2)
            if 'f' in self.alm_hc:
                cons += torch.mean(self.lambda_f * c)
            else:
                obj += self.alm_L * torch.mean(c ** 2)
            loss = obj + cons + loss_u + loss_b + loss_f - loss_u - loss_b - loss_f

        return loss

    def target_loss(self):
        if torch.is_grad_enabled():
            self.optimizer.zero_grad()

        u_pred = self.net_u(self.x_u, self.t_u)
        u_pred_lb = self.net_u(self.x_bc_lb, self.t_bc_lb)
        u_pred_ub = self.net_u(self.x_bc_ub, self.t_bc_ub)
        if self.nu != 0:
            u_pred_lb_x, u_pred_ub_x = self.net_b_derivatives(u_pred_lb, u_pred_ub, self.x_bc_lb, self.x_bc_ub)
        f_pred = self.net_f(self.x_f, self.t_f)

        loss_u = torch.mean((self.u - u_pred) ** 2)
        loss_b = torch.mean((u_pred_lb - u_pred_ub) ** 2)
        if self.nu != 0:
            loss_b += torch.mean((u_pred_lb_x - u_pred_ub_x) ** 2)
        loss_f = torch.mean(f_pred ** 2)

        loss = self.alm_L * loss_f + loss_u + loss_b - loss_u - loss_b
        return loss

    def soft_constraint_loss_f(self):
        if torch.is_grad_enabled():
            self.optimizer.zero_grad()

        u_pred = self.net_u(self.x_u, self.t_u)
        u_pred_lb = self.net_u(self.x_bc_lb, self.t_bc_lb)
        u_pred_ub = self.net_u(self.x_bc_ub, self.t_bc_ub)
        if self.nu != 0:
            u_pred_lb_x, u_pred_ub_x = self.net_b_derivatives(u_pred_lb, u_pred_ub, self.x_bc_lb, self.x_bc_ub)
        f_pred = self.net_f(self.x_f, self.t_f)

        loss_u = torch.mean((self.u - u_pred) ** 2)
        loss_b = torch.mean((u_pred_lb - u_pred_ub) ** 2)
        if self.nu != 0:
            loss_b += torch.mean((u_pred_lb_x - u_pred_ub_x) ** 2)
        loss_f = torch.mean(f_pred ** 2)

        loss = loss_u + loss_b + loss_f - loss_b - loss_u
        return loss

    def soft_constraint_loss_u(self):
        if torch.is_grad_enabled():
            self.optimizer.zero_grad()

        u_pred = self.net_u(self.x_u, self.t_u)
        u_pred_lb = self.net_u(self.x_bc_lb, self.t_bc_lb)
        u_pred_ub = self.net_u(self.x_bc_ub, self.t_bc_ub)
        if self.nu != 0:
            u_pred_lb_x, u_pred_ub_x = self.net_b_derivatives(u_pred_lb, u_pred_ub, self.x_bc_lb, self.x_bc_ub)
        f_pred = self.net_f(self.x_f, self.t_f)

        loss_u = torch.mean((self.u - u_pred) ** 2)
        loss_b = torch.mean((u_pred_lb - u_pred_ub) ** 2)
        if self.nu != 0:
            loss_b += torch.mean((u_pred_lb_x - u_pred_ub_x) ** 2)
        loss_f = torch.mean(f_pred ** 2)

        loss = loss_u + loss_b + loss_f - loss_b - loss_f
        return loss

    def soft_constraint_loss_b(self):
        if torch.is_grad_enabled():
            self.optimizer.zero_grad()

        u_pred = self.net_u(self.x_u, self.t_u)
        u_pred_lb = self.net_u(self.x_bc_lb, self.t_bc_lb)
        u_pred_ub = self.net_u(self.x_bc_ub, self.t_bc_ub)
        if self.nu != 0:
            u_pred_lb_x, u_pred_ub_x = self.net_b_derivatives(u_pred_lb, u_pred_ub, self.x_bc_lb, self.x_bc_ub)
        f_pred = self.net_f(self.x_f, self.t_f)

        loss_u = torch.mean((self.u - u_pred) ** 2)
        loss_b = torch.mean((u_pred_lb - u_pred_ub) ** 2)
        if self.nu != 0:
            loss_b += torch.mean((u_pred_lb_x - u_pred_ub_x) ** 2)
        loss_f = torch.mean(f_pred ** 2)

        loss = loss_u + loss_b + loss_f - loss_u - loss_f
        return loss