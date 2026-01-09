import numpy as np
from boiteparametree import BoiteParametree

class AddBiais(BoiteParametree) :
    def __init__(self, biais):
        super().__init__(biais)
    
    def operations(self):
        return self.inputs + self.param
    
    def gradient(self, derivee_output):
        return np.ones_like(self.inputs) * derivee_output
    def gradient_param(self, derivee_output):
        r = np.ones_like(self.param) * derivee_output
        return r.sum(axis=0).reshape(1, self.param.shape[1])