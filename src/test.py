#newshape_input =  rng.standard_normal((100,30))100sample rows , 30 number feature cols 
# newshape_input =  rng.standard_normal((100,30))
# z = xw+b
# in matmul we use (100*30) * (30*20) 
# Variable	Expected shape
# X	(100, 30)
# W	(30, 20)
# Z	(100, 20)
# A	(100, 20)
import numpy as np 
def softmax(x):
    x= np.array(x)
    A  =  np.exp(x-np.max(x, axis=1,keepdims=True))
    B = np.sum(A, axis=1, keepdims=True)
    return A/B


def CCEntropy( Predicted , Target):
    save = np.clip(Predicted, 0.0000001, 1)
    loss = Target * np.log(save)
    loss = -1 * (np.sum(loss, axis=1))      
    loss =  np.mean(loss)
    return loss
p = [[1.0, 0.0],
     [0.0, 1.0]]

t = [[0, 1],
     [1, 0]]
CCEntropy(p, t)
#fact : 
# while preparing the predicted input array [[0.9, 0.1],[0.7, 0.3],[0.8, 0.2]] target : [[1,0],[1,0],[1,0]]
#the predicted input shape is (3,3) so we apply a multiplication for target with P 
# result this 1	[0.9, 0]	0.9 |  [0.8, 0] 0.8  | [0.7, 0]	0.7
#afer sum we get 0.9 0.7 0.8
#this is loss = Target * np.log(Predicted)

### 100 SAMPLE 2 CLASSES
# in our case we have 100 sample with 2 classes M and B 
#2 possibe predicted classes , 
# A real target telling us which class is correct
# #
# Sample	Predicted B	Predicted M	Target
# 1	          0.9              0.1     [1, 0]
# 2	          0.3	          0.7	     [0, 1]
# 3	          0.8       	0.2       [1, 0]

# our loss formula contain the - product of target and log(predicted)
# for example the prediction is [0.9  , 0.1] , and the target is [1,0]
# the loss is == [1,0]*[log(0.9), log(0.1)]
# #result [log(0.9),0] 
##is not end yet , its just the first sample 
     #   | -0.105  0|
     #   | 0  -0.357|
#LOSS =  |-0.223   0|

# we use np.sum(loss, axis=1) numpy adds values horizontally across the columns 
##
     #   | -0.105 +  0|
     #   | 0  + -0.357|
#LOSS =  |-0.223 +   0|

# p = np.array([[0.9,0.1],[0.8,0.8]])
# t = [[1,0],[0,1]]
# print(CCEntropy(p,t)) == 0.1642 == > explain the average cce loss for 2 sample 
## means the model average loss across those sample is ~0.1643

# rngit ag = np.random.default_rng(seed=42A
#softmax ::
# mash =  rng.standard_normal((100,2))
# S = softmax(mash)
# print(S.shape)
# s = np.sum(S, axis=1)
# print(s)



# Xtrain(455,23)->L0->L1->L2->softmax->CCE

# after using the dataset input features and use the hidden layer and setting softmax as the final layer
#now we need to test cce to get the loss and correct the weight afterward 
#  here we use the A as predicted input , rememeber that A is the sigmoid output of the last hidden layer
# then we use y_train as Target inside the CCE , 
##first remarque Target shape (445,) doesnt fit the cce function , so we use np.eye(2)[oldtarget]
# we get (445,2) , were good now , to calculate the loss , booom loss ==0.6956292393708954 
#here the loss tells us how wrong the model prediction are , then we use gredient to determine 
#how to adjust the weights to reduce that loss Wnew =  Wold - (LR*Gredient) 
### Biig But | we need to get the average loss for all the samples, so we use 
# W_new =  W_old -  lr * gredient
#  bit not any gredient we use the Batch Gradient Descent for all samples
## the formula here 
##W_new =  W_old - lr * (A2)
## big things happend , well first 
## W_new =  W_old - lr * (A2) its not the easy  we have a lot of things to add 
##Wnew2 =  W2old - Lr *Dw2 
## Dw2 === weight gradient
###############A1 is the layer before activation softmax
################CCE must recieve A2 , the softmax prediction(455,2)
###############
## but this shit shit not over yet , after mulitple line of mathematicall experssions
## we get Dw2 = Atranpose @ Dz2
# and Dz2 =  A2 -Traget /NUMBER OF SAMPLE 455
# THE COMPLETE process is  
# Calculate dZ2.
# Calculate dW2.
# 1. Update W2 
# and no extra decision by 455 when calculating Dw2
# and same thing for the bias B2new  =  B2old -Lr *db2