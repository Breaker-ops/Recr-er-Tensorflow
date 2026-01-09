import numpy as np

class Loss :
    def __init__(self, prediction, target):
        self.prediction = prediction
        self.target = target

    def forward(self) :
        return np.mean(( self.target - self.prediction ) ** 2)
    
    def backward(self) :
        return -2 * (self.target - self.prediction)