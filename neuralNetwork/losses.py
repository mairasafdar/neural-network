import numpy as np

def mse(y_true, y_pred): #mean squared error
    return np.mean(np.power(y_pred - y_true, 2)) # E = 1/n*sumof(yi* - yi)^2

def mse_prime(y_true, y_pred): #deriavtive of mean squared function
    return 2 * (y_pred - y_true) / np.size(y_true) # dE/dE=  2/n(y-y*)

#BINARY CROSS ENTROPY LOSS:
#we are given a vector containing desired out put of neural network + Y* = [y1*, y2* etc]
#use binary cross entropy bc we are making a binary classification for the outputs
#ie each of values inside Y* vector must be 0 or 1
#actual values of y are inside Y vecotr = Y[y1, y2 ..]

#E = -1/n sum of yi*log(yi) + (1-yi*)log(1-yi)
#then derivative of above dE/dY = 1/n((1-yi*)/(1-yi*) - yi*/yi))

def binary_cross_entropy(y_true, y_pred):
    return -np.mean(y_true * np.log(y_pred)) + (1 - y_true) * np.log(1 - y_pred)

def binary_cross_entropy_prime(y_true, y_pred):
    return ((1- y_true) / (1 - y_pred) - y_true / y_pred) / np.size(y_true)


