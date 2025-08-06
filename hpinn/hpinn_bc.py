import torch
import numpy as np
import deepxde as dde
from hpinn_config import *

def interface12(x, _):
    return torch.isclose(x[1], torch.tensor(-1.0))


def interface23(x, _):
    return torch.isclose(x[1], torch.tensor(0.0))


def interface12_ReE(inputs, outputs, X):
    return getE(outputs, 1, "Re") - getE(outputs, 2, "Re")


def interface12_ImE(inputs, outputs, X):
    return getE(outputs, 1, "Im") - getE(outputs, 2, "Im")


def interface12_dReE(inputs, outputs, X):
    return dde.grad.jacobian(outputs, inputs, i=getEcomp(1, "Re"), j=1) - \
           dde.grad.jacobian(outputs, inputs, i=getEcomp(2, "Re"), j=1)


def interface12_dImE(inputs, outputs, X):
    return dde.grad.jacobian(outputs, inputs, i=getEcomp(1, "Im"), j=1) - \
           dde.grad.jacobian(outputs, inputs, i=getEcomp(2, "Im"), j=1)


def interface23_ReE(inputs, outputs, X):
    return getE(outputs, 2, "Re") - getE(outputs, 3, "Re")


def interface23_ImE(inputs, outputs, X):
    return getE(outputs, 2, "Im") - getE(outputs, 3, "Im")


def interface23_dReE(inputs, outputs, X):
    return dde.grad.jacobian(outputs, inputs, i=getEcomp(2, "Re"), j=1) - \
           dde.grad.jacobian(outputs, inputs, i=getEcomp(3, "Re"), j=1)


def interface23_dImE(inputs, outputs, X):
    return dde.grad.jacobian(outputs, inputs, i=getEcomp(2, "Im"), j=1) - \
           dde.grad.jacobian(outputs, inputs, i=getEcomp(3, "Im"), j=1)


def boundary1_leftright(x, on_boundary):
    return x[1] <= -1 and torch.isclose(abs(x[0]), torch.tensor(6.0))


def boundary1_bottom(x, on_boundary):
    return torch.isclose(x[1], torch.tensor(-3.0))


def boundary2(x, on_boundary):
    return on_boundary and -1 <= x[1] <= 0


def boundary3_leftright(x, on_boundary):
    return x[1] >= 0 and torch.isclose(abs(x[0]), torch.tensor(6.0))


def boundary3_top(x, on_boundary):
    return torch.isclose(x[1], torch.tensor(6.0))

def on_convection_boundary(x, on_boundary):
    return (
        np.isclose(x[0], 0) |
        np.isclose(x[0], 2*np.pi)
    )


def feature_transform(inputs):
    # Periodic BC in x
    P = BOX[1][0] - BOX[0][0] + 2 * DPML
    w = 2 * np.pi / P
    x, y = w * inputs[:, :1], inputs[:, 1:]
    return torch.cat(
        (
            torch.cos(x),
            torch.sin(x),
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
            # y,
            # torch.cos(OMEGA * y),
            # torch.sin(OMEGA * y),
        ),
        dim=1,
    )


def output_transform(inputs, outputs):
    x, y = inputs[:, :1], inputs[:, 1:]

    # 1 <= eps <= 12
    eps = 1 + 11 * torch.sigmoid(outputs[:, -1:])

    # Continuity of E and dE/dy
    P = 12
    c, d = -1, 0
    w = 2 * np.pi / P
    e = torch.cat(
        (
            torch.cos(w * x),
            torch.sin(w * x),
            torch.cos(2 * w * x),
            torch.sin(2 * w * x),
        ),
        dim=1,
    )
    units = 16
    ReN1 = torch.nn.Linear(e.size(1), units)(e)
    ReN1 = torch.nn.Tanh()(ReN1)
    ReN1 = torch.nn.Linear(units, 1)(ReN1) * 0.1
    ReN2 = torch.nn.Linear(e.size(1), units)(e)
    ReN2 = torch.nn.Tanh()(ReN2)
    ReN2 = torch.nn.Linear(units, 1)(ReN2) * 0.1
    ImN1 = torch.nn.Linear(e.size(1), units)(e)
    ImN1 = torch.nn.Tanh()(ImN1)
    ImN1 = torch.nn.Linear(units, 1)(ImN1) * 0.1
    ImN2 = torch.nn.Linear(e.size(1), units)(e)
    ImN2 = torch.nn.Tanh()(ImN2)
    ImN2 = torch.nn.Linear(units, 1)(ImN2) * 0.1

    y1 = y - c
    y1 = y1 * torch.abs(y1)
    y2 = y - d
    y2 = y2 * torch.abs(y2)
    ReE = outputs[:, :1] + ReN1 * y1 + ReN2 * y2
    ImE = outputs[:, 1:2] + ImN1 * y1 + ImN2 * y2
    E = torch.cat((ReE, ImE), dim=1)

    # Zero Dirichlet BC
    a, b = -3, 6
    E = (1 - torch.exp(a - y)) * (1 - torch.exp(y - b)) * E
    return torch.cat((E, eps), dim=1)