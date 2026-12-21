import numpy as np

def forward_pass(x: list, weights: list, biases: list) -> dict:
    activation=np.asarray(x,dtype=np.float64); 
    activations=[activation.copy()]; pre_activations=[]
    for index,(weight,bias) in enumerate(zip(weights,biases)):
        weight=np.asarray(weight,dtype=np.float64); 
        bias=np.asarray(bias,dtype=np.float64); 
        pre_activation=weight@activation+bias; 
        pre_activations.append(pre_activation.copy()); 
        activation=pre_activation if index==len(weights)-1 else np.maximum(0.0,pre_activation); activations.append(activation.copy())
    clean=lambda arrays:[[round(float(v),4) for v in array] for array in arrays]
    return {
        "activations":clean(activations),
        "pre_activations":clean(pre_activations)
    }