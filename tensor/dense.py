import numpy as np
from dot import Dot
from add import AddBiais
from sigmoid import Sigmoid
from loss import Loss
from boiteparametree import BoiteParametree

class Dense :
    def __init__(self, neurons, activation=None) :
        self.neurons = neurons
        self.activation = activation
        self.initialisation = False
        self.params = []
        self.derivee_params = []

    def build(self, inputs) :
        np.random.seed(42)
        self.weights = np.random.randn(inputs.shape[1], self.neurons)
        self.biais = np.random.randn(1, self.neurons)
        self.params.append(self.weights)
        self.params.append(self.biais)
        self.suite = [Dot(self.params[0]), AddBiais(self.params[1])]
        if self.activation :
            self.suite.append(self.activation)
        
    def forward(self, inputs) :
        if not self.initialisation :
            self.build(inputs)
            self.initialisation = True
        
        for boite in self.suite :
            inputs = boite.forward(inputs)
        
        self.output = inputs
        return self.output
    def backward(self, derivee_ouput) :
        for boite in reversed(self.suite) :
            derivee_ouput = boite.backward(derivee_ouput)
        
        self.derivee_input = derivee_ouput

        self.get_layers_param()
        return self.derivee_input
    
    def get_layers_param(self) :
        for boite in self.suite :
            if issubclass(boite.__class__, BoiteParametree) :
                self.derivee_params.append(boite.derivee_param)