from layer import Layer
import numpy as np

class Dense(Layer):
    def __init__(self, input_size, output_size):
        self.weights = np.random.randn(output_size, input_size)
        self.bias = np.random.randn(output_size, 1)

    def forward(self, input):
        self.input = input #matrix of x
        return np.dot(self.weights, self.input) + self.bias #y = wx + b
        #returns y (j*1) = dot product of weight matrix j*i, by x column vector i*1, + b vector j*1

    def backward(self, output_gradient, learning_rate):
        #output_gradient also equals dE/dY = dE/dB, bc dE/dB = dE/dY* dY/dB and dY/dB = 1 bc y = wx + b

        weights_gradient = np.dot(output_gradient, self.input.T)
        # so weight dE/dW = dE/dY * dy/dW = dE/dY * X^t (transpose of matrix of x -input- values)

        input_gradient = np.dot(self.weights.T, output_gradient)
        # dE/dX = W^t * dE/dYdE/dX = dE/dY * dY/dX, and bc dY/dX = W^t (weight matrix transpose bc y=wx+b)

        self.weights -= learning_rate * weights_gradient
        self.bias -= learning_rate * output_gradient
        #updating parameters with gradient descent after figuring out weight gradient

        return input_gradient
        #return dE/dX - derivative of error with respect to the input (that goes backwards into the next)
