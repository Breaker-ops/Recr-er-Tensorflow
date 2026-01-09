import numpy as np
from dot import Dot
from add import AddBiais
from sigmoid import Sigmoid
from loss import Loss
from boiteparametre import BoiteParametre


class Dense :
    def __init__(self, neurons, activation=None):
        self.neurons = neurons
        self.activation = activation
        self.params = []
        self.initialisation = True
        self.suite = []

    def build(self, inputs) :
        np.random.seed(42)
        self.weights = np.random.randn(inputs.shape[1], self.neurons)
        self.biais = np.random.randn(1, self.neurons)
        self.params.append(self.weights)
        self.params.append(self.biais)
        self.suite = [Dot(self.params[0]), AddBiais(self.params[1])]
        if self.activation :
            self.suite.append(Sigmoid())

    def forward(self, inputs) :
        if self.initialisation :
            self.build(inputs)
            self.activation = False
        
        for boite in self.suite :
            inputs = boite.forward(inputs)

        self.output = inputs
        return self.output

    def backward(self, derivee_ouput) :

        self.suite.reverse()

        for boite in self.suite :
            derivee_ouput = boite.backward(derivee_ouput)

        self.derivee_input = derivee_ouput

        self.get_layers_gradient()
        
        return  self.derivee_input
    def get_layers_gradient(self) :
        self.derivee_params = []
        for couche in self.suite :
            if issubclass(couche.__class__, BoiteParametre) :
                self.derivee_params.append(couche.derivee_param)

    def __repr__(self):
        chaine = f"DenseLayer(neurons={self.neurons})"
        if self.activation :
            chaine += " avec sigmoîd"
        return chaine
    

X = np.array([
    [1, 4],
    [3, 3],
    [1, 1],
    [8, 9],
])

D = Dense(neurons=2)
print(D.forward(X).shape)
dout = np.array([
    [1, 3],
    [0, 2],
    [3, 3],
    [8, 6]
])
d_input = D.backward(dout)
print(D.params)
print(D.derivee_params)
"""

comment parcourir des tableaux à 3 dimensions avec while et do while.
Chercher les differentes facons de copier un tableau dans un autre

"""