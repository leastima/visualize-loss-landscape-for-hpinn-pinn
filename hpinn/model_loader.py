import os
from hpinn_label_net import *
from systems_pbc import *
from utils import *
from visualize import *
from pde_data_loader import *
import random


def load(pde_data, net, optimizer_name, lr, L, activation,
         loss_style, hc, alm_hc, alm_L, cuda_id, regularization, regu_weight,
         model_file):
    model = PhysicsInformedNN_pbc(pde_data.system, pde_data.X_u_train, pde_data.u_train, pde_data.X_f_train,
                                  pde_data.bc_lb, pde_data.bc_ub, pde_data.X_star, pde_data.u_star,
                                  pde_data.layers, pde_data.G,
                                  pde_data.nu, pde_data.beta, pde_data.rho,
                                  optimizer_name, lr, net, None, None, L, activation,
                                  loss_style, hc=hc, record=0, alm_hc=alm_hc, alm_L=alm_L,
                                  cuda_id=cuda_id,
                                  regularization=regularization, regu_weight=regu_weight,
                                  dropout=0)

    if model_file:
        assert os.path.exists(model_file), model_file + " does not exist."
        stored = torch.load(model_file, map_location=lambda storage, loc: storage, weights_only=False)

        if 'state_dict' in stored.keys():
            model.dnn.load_state_dict(stored['state_dict'])
        if 'lambda_f' in stored.keys():
            model.lambda_f = stored['lambda_f']
        if 'lambda_b' in stored.keys():
            model.lambda_b = stored['lambda_b']
        if 'lambda_u' in stored.keys():
            model.lambda_i = stored['lambda_u']
        if 'penalty_number' in stored.keys():
            model.mu_all = stored['penalty_number']

        print('record error :', stored['acc'])

        model.dnn.eval()
        u_pred = model.predict(pde_data.X_star)
        error_u_relative = np.linalg.norm(pde_data.u_star - u_pred, 2) / np.linalg.norm(pde_data.u_star, 2)
        print('check error : %e' % (error_u_relative))

    return model
