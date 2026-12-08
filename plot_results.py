import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


plt.rcParams['font.family'] = 'serif' # or 'sans-serif' or 'monospace'
plt.rcParams['font.serif'] = 'cmr10'
plt.rcParams['font.sans-serif'] = 'cmss10'
plt.rcParams['font.monospace'] = 'cmtt10'
plt.rcParams['axes.formatter.use_mathtext'] = True # to fix the minus signs
plt.rcParams.update({'font.size': 16})
plt.rc('text', usetex=True)

colors = ['#264653','#2a9d8f','#e9c46a']



def plot_mse(results, ylabel, ylim=None):
    out = pd.read_csv(f'./results_mod0/{results}.csv', delimiter=',')
    x_out = np.arange(0.0, 0.525, 0.025)
    out = out.set_index('sigma')
    df = out.reset_index().melt(id_vars=['sigma', 'batch'], var_name='Method', value_name='MSE')
    
    fig, ax = plt.subplots(figsize=(13, 5))
    #sns.set(rc={'figure.figsize': (15, 5)})
    #sns.set_style({'grid.linestyle': '-', 'grid.color': 'gray', 'axes.facecolor': 'white', 'xtick.direction': 'out'})
    #plt.ticklabel_format(axis='both', style='sci', scilimits=(1,1))
    p = sns.lineplot(x='sigma', y='MSE', hue='Method', palette=['#0E172A', '#EB811B', colors[1]], marker='.', markeredgecolor='none', data=df)
    p.set_xticks(x_out)
    p.set_xticklabels(np.round(np.sqrt(x_out), 2))
    # remove borders except the bottom one
    for s in ['top', 'right', 'left']:
        ax.spines[s].set_visible(False)
    #sns.despine(bottom=True)
    
    ax.grid(linestyle='-', alpha=0.4)
    # Remove y ticks but not y labels
    ax.tick_params(axis='y', which=u'both', length=0)
    plt.xlim(0, max(x_out))
    if ylim is not None:
        plt.ylim(ylim[0], ylim[1])
    plt.xlabel(r'$\sigma$', fontsize=20)
    plt.ylabel(ylabel, fontsize=20)
    #plt.show()
    image_format = 'pdf' # e.g .png, .svg, etc.
    plt.savefig(f'./figures_mod0/{results}.{image_format}', bbox_inches='tight', format=image_format, dpi=1200)


files = ['mse_d_multiple_run', 'mse_inc_multiple_run', 'mse_alpha_multiple_run', 'mse_theta_multiple_run', 'mse_xt0_multiple_run']
#for f in files:
#   plot_mse(f)


plot_mse('mse_d_multiple_run', r'MSE on $d^u$')
plot_mse('mse_inc_multiple_run', r'MSE on $\Delta$', ylim=(None,0.40))
plot_mse('mse_xt0_multiple_run', r'MSE on $x^u_{t^u_1}$', ylim=(None,0.14))
plot_mse('mse_alpha_multiple_run', r'MSE on $\alpha$', ylim=(None,0.000037))
plot_mse('mse_theta_multiple_run', r'MSE on $\theta$', ylim=(-0.00005,0.0022))



## --- size increments ---
#out = pd.read_csv('mse_inc_multiple_run.csv', delimiter=',')
#out = out.set_index('sigma')
#df = out.reset_index().melt(id_vars=['sigma', 'batch'], var_name='Method', value_name='MSE')
#fig, ax = plt.subplots(figsize=(15, 5))
#sns.lineplot(x='sigma', y='MSE', hue='Method', palette=['#0E172A', '#EB811B', colors[1], colors[2], colors[4], '#8BCD6A'], marker='.', markeredgecolor='none', data=df)
#ax.set_xticks(x_inc)

## to display sqrt(sigma) instead
#plt.rc('text', usetex = True)
#ax.set_xticklabels(round(np.sqrt(x_inc), 3))
#plt.xlabel(r'$\sqrt{\sigma}$', fontsize=18)
#plt.ylabel('MSE on size increment', fontsize=18)
##plt.title(r'Noise on $\alpha$ and $\theta$ and scale 1')
##plt.show()
#plt.savefig('mse_size_increment.pdf')

