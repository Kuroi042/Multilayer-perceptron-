import numpy as np 
 
def sigmoid(x):
    x= np.array(x)
    return np.where(
        x>=0,
        1/(1+np.exp(-x)),
        np.exp(x) / (1+np.exp(x))
        )

x= np.array([-2, 0, 2])

def sigmoid_derivative(x):
    x= np.array(x)
    return x*(1-x)

def softmax(x):
    x= np.array(x)
    A  =  np.exp(x-max(x))
    B = np.sum(A)
    return A/B

A = [0.5,0.8,0.2]
print(sigmoid_derivative(A))

