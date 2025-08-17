import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from dense import Dense
from activation_functions import Tanh, Sigmoid
from losses import mse, mse_prime
from network import predict
#basically train to make it learn that 0,1 or 1,0 =1 and 0,0 or 1,1 =0.
#i.e it will predict based on two x inputs 1 or 0 or both, compare its prediction with real answer and adjust weights


#designed the dense layer to expect a column vector as input (x)

X = np.reshape([[0, 0], [0, 1], [1, 0], [1, 1]], (4, 2, 1))
#[4, 2, 2] means: 4 "blocks" (first axis), Each block contains 2 row (second axis), Each row has 1 elements (third axis)
# so basically flattening the x input= 4*2 into a 8*1, bc y= wx+b matrix multlication x needs to be i*1 vector

Y = np.reshape([[0], [1], [1], [0]], (4, 1, 1)) # now 4*1 - row*col

network = [
    Dense(2, 3),
    Tanh(),
    Dense(3,1),
    Tanh()
]

epochs = 10000 #no. of times to pass thru whole dataset in training

learning_rate = 0.1 #use in gradient descent bc new updated weight = W old - learning_rate*dE/dY

#training code:
for epoch in range(epochs):
    error = 0
    for x, y in zip(X, Y): #for every pair x y in data set - zip ties them together
        #forward propagation:
        output = predict(network, x) #compute output of each layer until last layer output

        error ** mse(output, y) #just need error prime tho

        #backward propagation:
        error_grad = mse_prime(y, output)
        for layer in reversed(network):
            error_grad = layer.backward(error_grad, learning_rate)
            #pass derivative from error as parameter of backward method each time until lop ends
            #this is how every layer gets its own dE/dY

    error /= len(x)
    print('%d/%d' % (epoch + 1, epochs))
    #no. iterations plus error

# decision boundary plot
points = []
for x in np.linspace(0, 1, 20): #creates an array of 20 evenly spaced points between 0 and 1.
    for y in np.linspace(0, 1, 20):
        z = predict(network, [[x], [y]]) #z is the output for each layer combination so 1,0 or 1,1 etc
        points.append([x, y, z[0,0]]) #adding z, y, z to points array. z[0,0] accesses first index of whatever was returned in output, either 1 or 0 - single element array in an array

points = np.array(points) #np.array() converts the points list into a NumPy array, which is more efficient for numerical operations and easier to work with for plotting.

fig = plt.figure() # new figure for plotting
ax = fig.add_subplot(111, projection="3d") #this adds a 3D subplot (projection="3d") to the figure fig. The 111 means that this is a 1x1 grid of subplots, and this is the first one (in this case, the only one

ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=points[:, 2], cmap="winter")
#ax.scatter() creates a 3D scatter plot.
#points[:, 0], points[:, 1], and points[:, 2] are slicing the points array to extract the x, y, and z coordinates for the scatter plot.
# c=points[:, 2] sets the color of each point according to the value of z (the prediction), and cmap="winter" specifies the color map used to represent the z values.

plt.show() #displays the plot












