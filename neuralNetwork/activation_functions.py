from activation import Activation
import numpy as np

class Tanh(Activation):
    def __init__(self):
        tanh = lambda x: np.tanh(x)  #f(x) = tanh(x)
        tanh_prime = lambda x: 1 - np.tanh(x)**2 #f'(x) = 1 - [tanh(x)]^2
        super().__init__(tanh, tanh_prime)
        #this tanhx function is non_linear so can use it to activate the output of other layers
        #bc without non-linear activation, the network is equiv to a line equation - not useful


#binary cross entropy is a logarithm function, which cannot take negative inputs
#so use sigmoind bc it's output are beetween zero and one

class Sigmoid(Activation):
    def __init__(self):
        def sigmoid(x):
            return 1 / (1 + np.exp(-x))

        def sigmoid_prime(x):
            s = sigmoid(x)
            return s * (1 - s)

        super().__init__(sigmoid, sigmoid_prime)

