import numpy as np


def get_alpha(data, cell_type='old'):
    numerator = np.array([])
    denominator = np.array([])
    for j in data.keys():
        try:
            u = data[j][cell_type]
        except:
            continue
        y = np.asarray(np.log(u['y_obs']))
        t = np.asarray(u['x_obs'])

        sum_yt = np.sum(y*(t - t[0]))
        sumy_sumt = np.sum(y)*np.sum(t - t[0])
        sumt2 = np.sum((t - t[0])**2)
        sum2t = np.sum(t - t[0])**2
    
        nj = y.shape[0]
    
        numerator = np.append(numerator, sum_yt - sumy_sumt / nj)
        denominator = np.append(denominator, sumt2 - sum2t / nj)
    
    alpha_hat = np.sum(numerator) / np.sum(denominator)
    return alpha_hat


def get_theta(data, alpha0):
    numerator = np.array([])
    denominator = np.array([])
    for i in list(data)[1:]:
        u0 = data[i]['old']
        y0 = np.asarray(u0['y_obs'])
        numerator = np.append(numerator, y0[0])

    for i in list(data)[:-1]:
        u = data[i]['old']
        y = np.asarray(u['y_obs'])
        t = np.asarray(u['x_obs'])
        denominator = np.append(denominator, y[-1]*np.exp(alpha0))  # alpha0 = alpha0*(t[-1]-t[0])
 
    theta0_hat = np.mean(numerator / denominator)
    return (theta0_hat, 1 - theta0_hat)

