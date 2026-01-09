import numpy as np
class Loss :    
    def forward(self, target, prediction) :
        self.target = target
        self.prediction = prediction
        assert self.target.shape == self.prediction.shape
        return np.mean((self.target - self.prediction) ** 2)
    
    def backward(self) :
        self.loss_derivee = -2 * (self.target - self.prediction)
        assert self.loss_derivee.shape == self.prediction.shape
        return self.loss_derivee