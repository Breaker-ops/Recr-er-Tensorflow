import numpy as np
from boiteparametree import BoiteParametree

class Dot(BoiteParametree) :
    def __init__(self, weight):
        super().__init__(weight)
    
    def operations(self):
        self.output = np.dot(self.inputs, self.param)
        return self.output

    def gradient(self, derivee_output):
        return np.dot(derivee_output, self.param.T)
    
    def gradient_param(self, derivee_output) : 
        return np.dot(self.inputs.T, derivee_output)
    
    def __repr__(self):
        return "Dot Product"