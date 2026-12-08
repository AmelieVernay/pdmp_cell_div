import json

import numpy as np
import matplotlib.pyplot as plt

from utils import NumpyEncoder


class Trajectory:
    def __init__(
            self,
            gen=0,
            alpha_old=np.maximum(0, np.random.normal(0.05, 0.00, 1)[0]),   # variance==0 --> model 0
            alpha_young=np.maximum(0, np.random.normal(0.09, 0.00, 1)[0]), # variance!=0 --> model 1
            status='old',
            sigma=0.25,         
            birth_time=0,
            birth_size=None,
        ):
        self.gen = gen
        self.alpha_old = alpha_old
        self.alpha_young = alpha_young
        self.status = status
        self.sigma = sigma
        self.birth_time = birth_time
        self.birth_size = np.random.uniform(2, 8, 1)*1 if birth_size is None else birth_size     

    def compute_parameters(self):
        self.alpha = self.alpha_old if self.status=='old' else self.alpha_young
        self.size_inc = np.random.normal(5, 1, 1)*1
        self.T1 = (self.birth_time + (1 / self.alpha)*np.log(1 + self.size_inc / self.birth_size))[0]

    @staticmethod
    def flow(t, x0, elong_rate, shift):
        return x0*np.exp(elong_rate*(t - shift)).reshape(-1)
    
    def set_true_traj(self):
        self.compute_parameters()
        self.x_true = np.linspace(self.birth_time, self.T1, num=20).reshape(-1)
        self.y_true = self.flow(self.x_true, self.birth_size, self.alpha, self.birth_time)
        self.death_size = self.y_true[-1]
    
    def simulate(self, first_obs=0):
        self.set_true_traj()
        self.x_obs = np.arange(first_obs, self.T1, 1)  # one obs. every 1' from first_obs to division
        self.last_obs = self.x_obs[-1]                 # first_obs should be last_obs + 1 of prev cell
        self.y_obs = self.flow(self.x_obs, self.birth_size, self.alpha, self.birth_time) + np.random.normal(0, self.sigma, len(self.x_obs))


# -------------------- simulation --------------------
def simulate_tree(noise, number_of_gen=100):
    # simulate first mother
    mother = Trajectory(birth_time=0, status='old', sigma=noise)
    mother.simulate()
    mother.theta = np.maximum(0, np.random.normal(0.53, 0.00, 1)[0])  # variance==0 --> model 0, variance!=0 --> model 1
    data = {0: {'old': vars(mother)}}
    
    for i in range(number_of_gen):
        theta_old = np.maximum(0, np.random.normal(0.53, 0.00, 1)[0])
        theta_young = 1 - theta_old
        # old daugther
        cell_old = Trajectory(gen=i, status='old', sigma=noise, birth_time=mother.T1, birth_size=theta_old*mother.death_size)
        cell_old.simulate(first_obs=mother.last_obs + 1)
        cell_old.theta = theta_old
        # young daugther
        cell_young = Trajectory(gen=i, status='young', sigma=noise, birth_time=mother.T1, birth_size=theta_young*mother.death_size)
        cell_young.simulate(first_obs=mother.last_obs + 1)
        cell_young.theta = theta_young
        # save attributes
        data[i + 1] = {
            'old': vars(cell_old),
            'young': vars(cell_young),
        }
        # update mother
        mother = cell_old
    
    with open('cells.json', 'w') as f:
        json.dump(data, f, indent=4, cls=NumpyEncoder)
    
    return data

