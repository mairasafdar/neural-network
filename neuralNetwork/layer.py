class Layer:
    def __init__(self):
        self.input = None
        self.output = None

    def forward(self, input):
        #this will return the output
        pass

    def backward(self, output_gradient, learning_rate):
        #output dradient is dE/dY of last layer calculated from mean squared of all errors
        #updates parameters and returns input gradient
        pass