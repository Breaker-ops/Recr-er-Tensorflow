from boite import Boite

class BoiteParametre(Boite) : 

    def __init__(self, param):
        self.param = param

    def backward(self, derive_output):

        self.derivee_param = self.gradient_param(derive_output)

        return super().backward(derive_output)

    def gradient_param(self, derive_output) :
        pass
