




# Dependencies
import torch

# I guess we're defining here our NN
weights = torch.randn(784, 10) / 784**0.5
weights.requires_grad_()
bias = torch.zeros(10, requires_grad=True)

# Fns
def log_softmax(x):
    return x - x.exp().sum(-1).log().unsqueeze(-1)

def model(xb):
    return log_softmax(xb @ weights + bias)

bs = 64 # batch size

xb = x_train[0:bs]