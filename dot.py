import numpy as np
from boiteparametre import BoiteParametre

class Dot(BoiteParametre) :
    
    def __init__(self, weights):
        super().__init__(weights)

    def operations(self):
        return np.dot(self.inputs, self.param)
    
    def gradient(self, derivee_output):
        return np.dot(self.inputs.T, derivee_output)
    
    def gradient_param(self, derive_output):
        
        return np.dot(self.inputs.T, derive_output)
    
    def __repr__(self):
        return "DotClass"