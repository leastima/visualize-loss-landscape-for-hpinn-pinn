import os
from hpinn_label_net import *
from systems_pbc import *
from utils import *
from visualize import *
import random


class pde_data_loader:
    def __init__(self, system, beta, nu, rho, seed, N_f, layers, xgrid, nt, u0_str, source):
        self.system = system
        self.seed = seed
        self.N_f = N_f

        self.xgrid = xgrid
        self.nt = nt

        if system == 'diffusion':  # just diffusion
            beta = 0.0
            rho = 0.0
        elif system == 'convection':
            nu = 0.0
            rho = 0.0
        elif system == 'rd':  # reaction-diffusion
            beta = 0.0
        elif system == 'reaction':
            nu = 0.0
            beta = 0.0

        self.nu = nu
        self.beta = beta
        self.rho = rho

        print('nu', nu, 'beta', beta, 'rho', rho)

        ############################
        # Process data
        ############################

        self.x = np.linspace(0, 2 * np.pi, xgrid, endpoint=False).reshape(-1, 1)  # not inclusive
        self.t = np.linspace(0, 1, nt).reshape(-1, 1)
        self.X, self.T = np.meshgrid(self.x, self.t)  # all the X grid points T times, all the T grid points X times
        self.X_star = np.hstack((self.X.flatten()[:, None], self.T.flatten()[:, None]))  # all the x,t "test" data

        # remove initial and boundaty data from X_star
        t_noinitial = self.t[1:]
        # remove boundary at x=0
        x_noboundary = self.x[1:]
        X_noboundary, T_noinitial = np.meshgrid(x_noboundary, t_noinitial)
        X_star_noinitial_noboundary = np.hstack((X_noboundary.flatten()[:, None], T_noinitial.flatten()[:, None]))
        # print(X_star_noinitial_noboundary.shape)

        # sample collocation points only from the interior (where the PDE is enforced)
        # set_seed(seed)
        self.X_f_train = sample_random(X_star_noinitial_noboundary, N_f, seed=seed)

        if 'convection' in system or 'diffusion' in system:
            self.u_vals = convection_diffusion(u0_str, nu, beta, source, xgrid, nt)
            self.G = np.full(self.X_f_train.shape[0], float(source))
        elif 'rd' in system:
            self.u_vals = reaction_diffusion_discrete_solution(u0_str, nu, rho, xgrid, nt)
            self.G = np.full(self.X_f_train.shape[0], float(source))
        elif 'reaction' in system:
            self.u_vals = reaction_solution(u0_str, rho, xgrid, nt)
            self.G = np.full(self.X_f_train.shape[0], float(source))
        else:
            print("WARNING: System is not specified.")

        self.u_star = self.u_vals.reshape(-1, 1)  # Exact solution reshaped into (n, 1)
        self.Exact = self.u_star.reshape(len(self.t), len(self.x))  # Exact on the (x,t) grid

        self.xx1 = np.hstack((self.X[0:1, :].T, self.T[0:1, :].T))  # initial condition, from x = [-end, +end] and t=0
        self.uu1 = self.Exact[0:1, :].T  # u(x, t) at t=0
        self.bc_lb = np.hstack((self.X[:, 0:1], self.T[:, 0:1]))  # boundary condition at x = 0, and t = [0, 1]
        self.uu2 = self.Exact[:, 0:1]  # u(-end, t)

        # generate the other BC, now at x=2pi
        self.t = np.linspace(0, 1, nt).reshape(-1, 1)
        self.x_bc_ub = np.array([2 * np.pi] * self.t.shape[0]).reshape(-1, 1)
        self.bc_ub = np.hstack((self.x_bc_ub, self.t))

        self.u_train = self.uu1  # just the initial condition
        self.X_u_train = self.xx1  # (x,t) for initial condition

        # parse the layers list here
        self.layers = [int(item) for item in layers.split(',')]
        self.layers.insert(0, self.X_u_train.shape[-1])
