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

# rngit ag = np.random.default_rng(seed=42)

#softmax ::
# mash =  rng.standard_normal((100,2))
# S = softmax(mash)
# print(S.shape)
# s = np.sum(S, axis=1)
# print(s)