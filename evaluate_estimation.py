import json
import time

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import mean_squared_error

from estimate_parameters import least_squares_estimation, naive_estimation
from population_parameters import get_alpha, get_theta
from simulate import simulate_tree
from utils import NumpyEncoder



def get_triplet(data, mother_id):
    u = data[mother_id]['old']
    yu = np.array(u['y_obs']); tu = np.array(u['x_obs'])
    u0 = data[mother_id + 1]['old']
    yu0 = np.array(u0['y_obs']); tu0 = np.array(u0['x_obs'])
    u1 = data[mother_id + 1]['young']
    yu1 = np.array(u1['y_obs']); tu1 = np.array(u1['x_obs'])
    return yu, tu, yu0, tu0, yu1, tu1


def get_true_triplet_parameters(data, mother_id):
    u = data[mother_id]['old']
    xut1 = u['y_true'][0]
    xud = u['y_true'][-1]
    alpha_u = alpha_u0 = u['alpha_old']
    alpha_u1 = u['alpha_young']
    theta = u['theta']
    d = u['T1']
    keys = ['xt0', 'alpha_u', 'alpha_u0', 'alpha_u1', 'theta', 'd', 'size_inc']
    return dict(zip(keys, np.array([xut1, alpha_u, alpha_u0, alpha_u1, theta, d, xud - xut1])))


def get_mse(result, parameter):
    param_true = np.array([result[i]['param_true'][parameter] for i in result])
    param_pred = np.array([result[i]['param_pred'][parameter] for i in result])
    return mean_squared_error(param_true, param_pred)


def run_estimation(data, method, **kwargs):
    result = {}
    birth_time_next = None
    
    start_time_test = time.time()
    for i in list(data)[:-1]:
        triplet = get_triplet(data, i)
        birth_time = triplet[1][0] if birth_time_next is None else birth_time_next
        
        # timeit for each triplet: not relevent on its own but ok to compare methods
        start_time = time.time()
        if method == 'full':
            best = least_squares_estimation(triplet, method, **kwargs)
        elif method == 'partial':
            best = least_squares_estimation(triplet, method, **kwargs)
            best['alpha_u'] = kwargs['alpha_u']
            best['alpha_u0'] = kwargs['alpha_u0']
            best['alpha_u1'] = kwargs['alpha_u1']
            best['theta'] = kwargs['theta']
        else:
            best = naive_estimation(triplet, method)
        
        birth_size = best['xt0']
        death_size = birth_size * np.exp(best['alpha_u'] * (best['d'] - birth_time))
        best['death_size'] = death_size
        best['size_inc'] = death_size - birth_size
        
        if method=='mid' and i>1:
            theta_prev = birth_size / (
                result[i-1]['param_pred']['xt0'] * np.exp(result[i-1]['param_pred']['alpha_u'] * (result[i-1]['param_pred']['d'] - result[i-2]['param_pred']['d']))
                )
            result[i-1]['param_pred']['theta'] = theta_prev
        end_time = time.time()
        best['time'] = end_time - start_time

        result[i] = {
            'method': method,
            'param_pred': best,
            'param_true': get_true_triplet_parameters(data, i),
            'next': str(i+1)  
        }
        birth_time_next = best['d']
    end_time_test = time.time()
    print()
    print(end_time_test - start_time_test)
    print()
    
    result.pop(0)
    result.pop(list(result)[-1])
    with open(f'./results_mod1/result_{method}.json', 'w') as f:
        json.dump(result, f, indent=4, cls=NumpyEncoder)
    
    return result



# faire un code générique prcq là c'est dégueu
# mais j'ai pas le temps de réflechir
def evaluate_estimation(sigma_range):
    results_d = pd.DataFrame({
        'sigma': sigma_range,
    })
    results_inc = pd.DataFrame({
        'sigma': sigma_range,
    })
    results_alpha = pd.DataFrame({
        'sigma': sigma_range,
    })
    results_theta = pd.DataFrame({
        'sigma': sigma_range,
    })
    results_xt0 = pd.DataFrame({
        'sigma': sigma_range,
    })
    results_time = pd.DataFrame({
        'sigma': sigma_range,
    })
    
    for method in ['full', 'partial', 'mid']:
        print(f'{method=}')
        mse_range_d = []
        mse_range_inc = []
        mse_range_alpha = []
        mse_range_theta = []
        mse_range_xt0 = []
        time_range = []
                
        for sigma in sigma_range:
            data = simulate_tree(sigma)
            # population parameters
            alpha_u = alpha_u0 = get_alpha(data, cell_type='old')
            alpha_u1 = get_alpha(data, cell_type='young')    
            theta = get_theta(data, alpha_u)
            # parameter estimation
            if method=='partial':
                res = run_estimation(data, method=method, alpha_u=alpha_u, alpha_u0=alpha_u0, alpha_u1=alpha_u1, theta=theta[0])
            else:
                res = run_estimation(data, method=method)
            
            mse_d = get_mse(res, 'd')
            mse_range_d.append(mse_d)
            mse_inc = get_mse(res, 'size_inc')
            mse_range_inc.append(mse_inc)
            mse_alpha = get_mse(res, 'alpha_u')
            mse_range_alpha.append(mse_alpha)
            mse_theta = get_mse(res, 'theta')
            mse_range_theta.append(mse_theta)
            mse_xt0 = get_mse(res, 'xt0')
            mse_range_xt0.append(mse_xt0)
            time_range.append(np.sum(np.array([res[i]['param_pred']['time'] for i in res])))
            
        results_d[method] = mse_range_d
        results_inc[method] = mse_range_inc
        results_alpha[method] = mse_range_alpha
        results_theta[method] = mse_range_theta
        results_xt0[method] = mse_range_xt0
        results_time[method] = time_range
    return results_d, results_inc, results_alpha, results_theta, results_xt0, results_time


# faire un code générique prcq là c'est dégueu
# mais j'ai pas le temps de réflechir
def multiple_run(sigma_range, n_rep):
    frames_d = []
    frames_inc = []
    frames_alpha = []
    frames_theta = []
    frames_xt0 = []
    frames_time = []
    for rep in range(n_rep):
        print(f'{rep=}')
        frame_d, frame_inc, frame_alpha, frame_theta, frame_xt0, frame_time = evaluate_estimation(sigma_range)
        frame_d['batch'] = [rep] * len(frame_d)
        frame_inc['batch'] = [rep] * len(frame_inc)
        frame_alpha['batch'] = [rep] * len(frame_alpha)
        frame_theta['batch'] = [rep] * len(frame_theta)
        frame_xt0['batch'] = [rep] * len(frame_xt0)
        frame_time['batch'] = [rep] * len(frame_time)        
        frames_d.append(frame_d)
        frames_inc.append(frame_inc)
        frames_alpha.append(frame_alpha)
        frames_theta.append(frame_theta)
        frames_xt0.append(frame_xt0)
        frames_time.append(frame_time)
    
    return pd.concat(frames_d), pd.concat(frames_inc), pd.concat(frames_alpha), pd.concat(frames_theta), pd.concat(frames_xt0), pd.concat(frames_time)

    
sigma_range = np.arange(0.0, 0.525, 0.025) 
# multiple run to get CI
out_d, out_inc, out_alpha, out_theta, out_xt0, out_time = multiple_run(sigma_range, 10)
out_d.to_csv('./results_mod0/mse_d_multiple_run.csv', index=False)
out_inc.to_csv('./results_mod0/mse_inc_multiple_run.csv', index=False)
out_alpha.to_csv('./results_mod0/mse_alpha_multiple_run.csv', index=False)
out_theta.to_csv('./results_mod0/mse_theta_multiple_run.csv', index=False)
out_xt0.to_csv('./results_mod0/mse_xt0_multiple_run.csv', index=False)
out_time.to_csv('./results_mod0/time_multiple_run.csv', index=False)
