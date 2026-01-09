from dense import Dense
from copy import deepcopy
import pickle
from sigmoid import Sigmoid
import numpy as np
from loss import Loss
class Model :
    def __init__(self, layers):
        self.layers = layers
        self.compiled = False
    def forward(self, inputs) :
        for layer in self.layers :
            inputs = layer.forward(inputs)
        
        self.output = inputs
        return self.output
    
    def backward(self, loss_derivee) :
        for layer in self.layers :
            layer.derivee_params = []

        for layer in reversed(self.layers) :
            loss_derivee = layer.backward(loss_derivee)
        
        self.derivee_input = loss_derivee


    def get_params(self) :
        for layer in self.layers :
            yield from layer.params
    
    def get_derivee_params(self) :
        for layer in self.layers :
            yield from layer.derivee_params
    
    def update(self) :
        for param, derive_param in zip(self.get_params(), self.get_derivee_params()) :
            param -= derive_param * self.learning_rate

    def compile(self, loss, learning_rate) :
        self.loss = loss
        self.learning_rate = learning_rate
        self.compiled = True

    def fit(self, X, Y, epochs, validation_data=None) :
        if validation_data :
            assert len(validation_data) == 2
            assert validation_data[0].shape[1] == X.shape[1]
            assert validation_data[1].shape[1] == Y.shape[1]
        self.history = []

        if not self.compiled :
            raise NotImplementedError("Pas de loss et de learning_rate")
        
        for epoch in range(epochs) :
            #forward pass
            prediction = self.forward(X)
            loss = self.loss.forward(Y, prediction)
            log = f"epoch { epoch + 1 } .................. Loss : {loss}"
            self.history.append(loss)

            #val loss 
            if validation_data :
                val_preds = self.forward(validation_data[0])
                val_loss = self.loss.forward(validation_data[1], val_preds)
                log += f"  - val_loss{val_loss}"
            print(log)
            #backward pass
            loss_derivee = self.loss.backward()
            self.backward(loss_derivee=loss_derivee)

            #update
            self.update()
        return self.history
    
    def save_model(self, file) :
        model_save = deepcopy(self)
        with open(file, "wb") as fic :
            pickle.dump(model_save, fic)