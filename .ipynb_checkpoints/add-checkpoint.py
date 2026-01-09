import numpy as np
from boiteparametre import BoiteParametre

class AddBiais(BoiteParametre) :
    def __init__(self, biais):
        super().__init__(biais)

    def operations(self):
        return self.inputs + self.param
    
    def gradient(self, derivee_output):
        return 1 * derivee_output
    
    def gradient_param(self, derive_output):
        return 1 * derive_output