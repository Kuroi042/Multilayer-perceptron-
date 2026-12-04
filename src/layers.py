from fn_split import x_train_, x_valid_, y_train, y_valid
from activations import sigmoid ,sigmoid_derivative ,softmax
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
    def __init__(self, in_features, _neurons, activation =  "sigmoid" ):
        self.in_features = in_features
        self._neurons = _neurons
        self.activation = activation
        self._bias  = np.zeros((1,_neurons), dtype=float)
        ## create weight for each feature input in a neuron
        self._weights = rng.standard_normal((in_features,_neurons))*0.01  #(number if input , Nueurons) 
    # accept the input shape of (input, features)
    def forward(self, x):
        # print(x.shape)
        # print("weight ", self._weights.shape)
        Z= (x @ self._weights) + self._bias # the wighted sum !
        A = (self.sigmoid_act(Z)) if self.activation == "sigmoid" else softmax(Z)
        return Z , A

    def CCEntropy(self, Predicted , Target):
        save = np.clip(Predicted, 0.0000001, 1) #prevent calculating log(0)
        # Target    = [1, 0]
        # Predicted = [0.9, 0.1]
        # [1,0]*[log(0.9),log(0.1)] = [log(0.9),0 ]
        #see test.py 
        loss = Target * np.log(save)
        loss = -1 * (np.sum(loss, axis=1))      
        loss =  np.mean(loss)
        return loss
            
    def sigmoid_act(self,z):
            return sigmoid(z)
    def derived_sigmoid(self, A):
         return sigmoid_derivative(A)

layer0 = Layer(30,20)
#newshape_input =  rng.standard_normal((100,30))100sample rows , 30 number feature cols 
# newshape_input =  rng.standard_normal((100,30))

newshape_input =  rng.standard_normal((100,30))
# print(newshape_input.shape)
#remmebre Z  = is the sigmoid output of AA 
Z , A= layer0.forward(newshape_input)
print(f"A0 {A.shape} , z: {Z.shape}")

layer1 = Layer(20,10)
Z , A= layer1.forward(A) #use A output as input in te net forwad because is the 
####new input 
print(f"A1 {A.shape} , z: {Z.shape}")

layer2 = Layer(10,2,activation="softmax")
Z , A= layer2.forward(A)
print(f"A2 {A.shape} , z: {Z.shape}")
print(A)
# print("derivedshape" ,D.shape)
# print("sss", Z.shape)
# layer1 = Layer(20,10)
# Z1 , A1= layer1.forward(A)
# layer2 = Layer(10,2)  
# Z2 , A2= layer2.forward(A1)

# Layer	Input shape	Weight shape	Output shape
# Layer 0	(100, 30)	(30, 20)	(100, 20)
# Layer 1	(100, 20)	(20, 10)	(100, 10)
# Layer 2	(100, 10)	(10, 2) 	(100, 2)

# Wnext =  (prev layer neurons , current layer neurons)