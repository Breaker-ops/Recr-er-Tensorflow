class Boite :
    
    def forward(self, inputs) :
        self.inputs = inputs

        self.output = self.operations()

        return self.output
    
    def backward(self, derivee_output) :
        self.derivee_input = self.gradient(derivee_output)

        return self.derivee_input
    
    def operations(self) :
        pass

    def gradient(self, derivee_output) :
        pass