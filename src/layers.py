from fn_split import x_train_, x_valid_, y_train, y_valid
from activations import sigmoid ,sigmoidprime
import random

import numpy as np
rng = np.random.default_rng(seed=42)

#big misunderstanding!! :
# in_feature in literally the number of feature each sample have
#for example we have 100 apple each apple has 100 feature inside a layer of30 neurons
#we declare layer(100,30) ,but if we want to declare a number of sample of 100 apple with 50 input feature
# we should use layer(50,30) , then use (100,50) in forwad function !!
class Layer:
    #input is the number of features
    def __init__(self, in_features, _neurons):
        self.in_features = in_features
        self._neurons = _neurons
        self._bias  = np.zeros((1,_neurons), dtype=int)
        ## create weight for each feature input in a neuron
        self._weights = rng.standard_normal((in_features,_neurons))*0.01  
    # accept the input shape of (input, features)
    def forward(self, x):
        print(x.shape)
        print("weight ", self._weights.shape)
        # x = np.reshape(x, (-1, self.in_features))
        matmul= (x @ self._weights) + self._bias
        return sigmoid(matmul)
    # def  actv_sigmoid(self,z):
    #     A =  sigmoid(z)
    #     return A

#30 input feature , 20 neurons
layer = Layer(30,20) #
#newshape for 100 input withn 30 feature 
newshape_input =  rng.standard_normal((100,30))
# result is the shape of (100 ,30) @ (30,50)
z= layer.forward(newshape_input)
dev_z =  sigmoidprime(z)
print(dev_z)
# print(z/)
# print(layer.actv_sigmoid(z))