import numpy as np
from boite import Boite

class Sigmoid(Boite) :
    
    def operations(self):
        return 1 / (1 + np.exp(-self.inputs))
    
    def gradient(self, derivee_output):
        
        return self.output * (1 - self.output) * derivee_output