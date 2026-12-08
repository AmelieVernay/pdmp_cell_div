import numpy as np
import pandas as pd


sigma = 0.25
parameter_results = [
    ('d', 'mse_d_multiple_run.csv'),
    ('size_inc', 'mse_inc_multiple_run.csv'),
    ('alpha',  'mse_alpha_multiple_run.csv'),
    ('theta', 'mse_theta_multiple_run.csv'),
    ('xt0', 'mse_xt0_multiple_run.csv'),
    ('time', 'time_multiple_run.csv'),
]

metrics = []
for p in parameter_results:
    results = pd.read_csv(f'./results_mod1/{p[1]}', delimiter=',')
    results = results.set_index('sigma')
    results = results.reset_index().melt(id_vars=['sigma', 'batch'], var_name='Method', value_name='MSE')
    df = results.groupby(['sigma', 'Method']).agg({'MSE': ['mean', 'std']}).reset_index()
    df.columns = df.columns.map('_'.join).str.strip('_')
    df = df[df['sigma'] == sigma]
    df = df.assign(parameter=p[0])
    metrics.append(df)


metrics = pd.concat(metrics)
metrics = metrics.drop(['sigma'], axis=1)
metrics = metrics.pivot(index='Method', columns='parameter')
metrics.columns = metrics.columns.map('_'.join).str.strip('_')
metrics = metrics.reset_index()
metrics = metrics.round(3)
metrics.to_csv('./results_mod1/metrics_sigma_05.csv', index=False)

