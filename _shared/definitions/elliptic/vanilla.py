# Native benchmark definitions. Training entry points are excluded.
import torch
import torch.nn as nn
import numpy as np

class Model(nn.Module):
    def __init__(self, hidden_dims):
        super(Model, self).__init__()
        self.layers = nn.ModuleList([
            nn.Linear(hidden_dims[i], hidden_dims[i+1])
            for i in range(len(hidden_dims)-1)
        ])
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
        self.act = nn.Tanh()

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = self.act(layer(x))
        x = self.layers[-1](x)
        return x

HIDDEN_DIMS_F = [2, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,20 ,1]
