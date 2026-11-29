from fn_split import x_train_, x_valid_, y_train, y_valid
import random
import numpy as np
rng = np.random.default_rng(seed=42)
class Layer:
    def __init__(self, _input, _neurons):
        self._input = _input
        self._neurons = _neurons
        self._bias  = np.ones((1,_neurons), dtype=int)
        self._weights = rng.standard_normal((_input,_neurons))*0.01

layer = Layer(100,16)
print(layer._weights.shape)
print((layer._bias.shape))