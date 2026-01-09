from boite import Boite

class BoiteParametree(Boite) : 
    def __init__(self, param):
        self.param = param
    
    def backward(self, derivee_output):
        assert derivee_output.shape == self.output.shape
        self.derivee_param = self.gradient_param(derivee_output)
        assert self.derivee_param.shape == self.param.shape, f"derivee_param {self.derivee_param.shape} et param {self.param.shape}"
        return super().backward(derivee_output)
    
    def gradient_param(self, derivee_output) :
        pass