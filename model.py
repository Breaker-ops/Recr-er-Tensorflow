import numpy as np
from dense import Dense
from sigmoid import Sigmoid
from dot import Dot

class Model :
    def __init__(self, layers):
        self.layers = layers

    def forward(self, inputs) :
        for layer in self.layers :
            inputs = layer.forward(inputs)

        self.output = inputs
        return self.output
    def backward(self, loss_derivee) :
        self.layers.reverse()
        for layer in self.layers :
            loss_derivee = layer.backward(loss_derivee)
        
        return None
    def get_params(self) :
        self.params = []
        for layer in self.layers :
            self.params.append(layer.params)
        
    def __repr__(self):
        r = "Layers ...................."
        for layer in self.layers :
            r += f" \n {str(layer)}"
        return r
X = np.array([
    [1, 4],
    [2, 2],
    [0, 2]
])
W = np.random.randn(2, 3)
Y = np.array([
    [5],
    [4],
    [2],
])
model = Model(layers=[
    Dense(neurons=3, activation=Sigmoid()),
    Dense(neurons=1)
])

out = model.forward(X)
d_out = np.random.randn(3, 1)
print("output : ", out.shape)

D = Dot(weights=W)
print(D.param)
#
comment parcourir des tableaux à 3 dimensions avec while et do while.
Chercher les differentes facons de copier un tableau dans un autre