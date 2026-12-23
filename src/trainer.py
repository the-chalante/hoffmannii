''' src/trainer.py

I guess here's where we define the training functions
'''

# Imports
import torch
from torch import nn

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.iptim.SGD(model.parameters(), lr=1e-3)