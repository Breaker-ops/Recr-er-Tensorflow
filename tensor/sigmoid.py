import numpy as np
from boite import Boite

class Sigmoid(Boite) :
    def operations(self):
        return 1 / (1 + np.exp(-1 * self.inputs))
    
    def backward(self, derivee_output):
        assert derivee_output.shape == self.output.shape
        return self.output * (1 - self.output) * derivee_output