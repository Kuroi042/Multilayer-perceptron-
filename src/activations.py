import numpy as np 
 
def sigmoid(x):
    x= np.array(x)
    return np.where(
        x>=0,
        1/(1+np.exp(-x)),
        np.exp(x) / (1+np.exp(x))
        )

x= np.array([-2, 0, 2])
print(sigmoid(x))   
    