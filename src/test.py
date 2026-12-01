# Variable	Expected shape
# X	(100, 30)
# W	(30, 20)
# Z	(100, 20)
# A	(100, 20)
import numpy as np 


def CCEntropy( Predicted , Target):
    save = np.clip(Predicted, 0.0000001, 1)
    loss = Target * np.log(save)
    loss = -1 * (np.sum(loss, axis=1))      
    loss =  np.mean(loss)
    print(loss)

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