import torch
import torch.nn as nn

import numpy as np

class BatchLinear(nn.Module):
    def __init__(self, n, n_in, n_out, bias=False, activation=nn.Identity()):
        super().__init__()
        self.n = n
        self.n_in = n_in
        self.n_out = n_out
        
        self.activation = activation
        
        self.weights = nn.Parameter(torch.empty(n, n_out, n_in))
        nn.init.uniform_(self.weights, -1, 1)
        
        if bias:
            self.biases = nn.Parameter(torch.zeros((self.n, self.n_out)), requires_grad=False)
            self.set_bias(bias) # assume no grad for bias
        else:    
            self.biases = nn.Parameter(torch.zeros((self.n, self.n_out)), requires_grad=False)
        
    def forward(self, x):
        return self.activation(torch.einsum('bni,nji->bnj', x, self.weights) + self.biases)
    
    def set_bias(self, bias, requires_grad=False):
        with torch.no_grad():
            if isinstance(bias, float):
                self.biases.copy_(bias*torch.ones((self.n, self.n_out)))
            else:
                self.biases = nn.Parameter(bias) # assume bias is the shape of (n, n_out)
        self.biases.requires_grad = requires_grad 
        
    def set_params(self, weight, idx=None, requires_grad=True):
        if idx is None:
        #  for all models, this output, all inputs
        #            |          |         | 
            idx = (slice(None), 0, slice(None))
        with torch.no_grad():
            self.weights[idx].copy_(weight)
        self.weights.requires_grad = requires_grad
        
class BatchFunc(nn.Module):
    def __init__(self, n, func, func_config={}):
        super().__init__()
        
        self.n = n
        self.n_params = func_config.get('n_params', 2)
        
        self.shape = (n,) + (self.n_params,)
        
        self.params = nn.Parameter(torch.randn((self.shape), requires_grad=True))
        
        self.func = func
        self.func_config = func_config
        
    def forward(self):
        return self.func(self.params, self.func_config)
    
    def surface(self):
        return self.params[:, 0].detach().numpy(), self.params[:, 1].detach().numpy(), self().detach().numpy()
    
    def step(self, optimizer):
        optimizer.zero_grad()
        loss = self()
        loss.sum().backward()
        optimizer.step()
        
    def trajectories(self, n_steps, optimizer):
        xs = np.zeros((n_steps+1, self.n))
        ys = np.zeros((n_steps+1, self.n))
        zs = np.zeros((n_steps+1, self.n))
        x, y, z = self.surface()
        xs[0], ys[0], zs[0] = x, y, z
        for step in range(1, n_steps):
            self.step(optimizer)
            x, y, z = self.surface()
            xs[step], ys[step], zs[step] = x, y, z
        return xs.T, ys.T, zs.T
 
    def set_params(self, params):
        with torch.no_grad():
            self.params = nn.Parameter(params)