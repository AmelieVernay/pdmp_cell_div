import json

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, minimize

from utils import NumpyEncoder



def full_triple_least_squares(x, yu, tu, yu0, tu0, yu1, tu1):
    xut1, alpha_u, alpha_u0, alpha_u1, theta, d = x
    n1 = np.linalg.norm(yu - xut1*np.exp(alpha_u*(tu - tu[0])), ord=2)**2
    n2 = np.linalg.norm(yu0 - theta*xut1*np.exp(alpha_u*(d - tu[0]))*np.exp(alpha_u0*(tu0 - d)), ord=2)**2
    n3 = np.linalg.norm(yu1 - (1 - theta)*xut1*np.exp(alpha_u*(d - tu[0]))*np.exp(alpha_u1*(tu1 - d)), ord=2)**2
    return n1 + n2 + n3


def partial_triple_least_squares(x, yu, tu, yu0, tu0, yu1, tu1, alpha_u, alpha_u0, alpha_u1, theta):
    xut1, d = x
    n1 = np.linalg.norm(yu - xut1*np.exp(alpha_u*(tu - tu[0])), ord=2)**2
    n2 = np.linalg.norm(yu0 - theta*xut1*np.exp(alpha_u*(d - tu[0]))*np.exp(alpha_u0*(tu0 - d)), ord=2)**2
    n3 = np.linalg.norm(yu1 - (1 - theta)*xut1*np.exp(alpha_u*(d - tu[0]))*np.exp(alpha_u1*(tu1 - d)), ord=2)**2
    return n1 + n2 + n3


def least_squares_estimation(triplet, method='full', **kwargs):
    yu, tu, yu0, tu0, yu1, tu1 = triplet
    cons = (
        {'type': 'ineq', 'fun': lambda x:  x[-1] - tu[-1]},  # x[-1] --> d
        {'type': 'ineq', 'fun': lambda x:  tu0[0] - x[-1]}
    )
    if method=='full':
        bounds = [(1e-6, None), (0, 0.2), (0, 0.2), (0, 0.2), (0, 1.0), (tu[-1], tu0[0])]
        x0 = [yu[0], 0.05, 0.05, 0.1, 0.5, tu[-1]]
        res = minimize(full_triple_least_squares, x0=x0, args=(yu, tu, yu0, tu0, yu1, tu1),
                       method='SLSQP', bounds=bounds, constraints=cons)
        
        best = res.x if res.success else np.full(len(x0), np.nan)
        keys = ['xt0', 'alpha_u', 'alpha_u0', 'alpha_u1', 'theta', 'd']
    else:
        bounds = [(1e-6, None), (tu[-1], tu0[0])]
        x0 = [yu[0], tu[-1]]
        args = (yu, tu, yu0, tu0, yu1, tu1)
        res = minimize(fun=lambda x: partial_triple_least_squares(x, *args, **kwargs), x0=x0,
                       method='SLSQP', bounds=bounds, constraints=cons)
        best = res.x if res.success else np.full(len(x0), np.nan)
        keys = ['xt0', 'd']
    return dict(zip(keys, best))


def linear_flow(x, a, b):
    return a + b*x  # linearization of a' * np.exp(x*b)


def fit_flow_curve(x, y, flow, **kwargs):
    try:
        popt, _ = curve_fit(flow, x, np.log(y + 0.1), **kwargs)
        a = np.exp(popt[0])
        b = popt[1]
    except RuntimeError as e:
        print(e)
    return a, b


def naive_estimation(triplet, method='inf'):
    yu, tu, yu0, tu0, yu1, tu1 = triplet
    birth_size, alpha_u = fit_flow_curve(tu - tu[0], yu, linear_flow)
    keys = ['xt0', 'alpha_u', 'd']

    if method not in ['inf', 'sup', 'mid', 'rnd']:
        print('Provide valid method.'); return
    
    elif method=='mid':
        return dict(zip(keys, np.array([birth_size, alpha_u, tu[-1] + 0.5*(tu0[0] - tu[-1])])))
        


