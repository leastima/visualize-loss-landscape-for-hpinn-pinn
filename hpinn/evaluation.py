"""
    The calculation to be performed at each point (modified model), evaluating
    the loss value, accuracy and eigen values of the hessian matrix
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from torch.autograd.variable import Variable

def eval_loss(net, model, use_cuda=False):
    """
    Evaluate the loss value for a given 'net' on the dataset provided by the loader.

    Args:
        net: the neural net model
        criterion: loss function
        loader: dataloader
        use_cuda: use cuda or not
    Returns:
        loss value and accuracy
    """
    correct = 0
    total_loss = 0
    total = 0 # number of samples

    if use_cuda:
        net.cuda()
    net.eval()

    rel_error, abs_error = model.evaluate()
    soft_loss, soft_loss_f, soft_loss_b, soft_loss_u, hard_loss, lag_loss = model.evaluate_loss()

    return rel_error, abs_error, soft_loss, soft_loss_f, soft_loss_b, soft_loss_u, hard_loss, lag_loss
