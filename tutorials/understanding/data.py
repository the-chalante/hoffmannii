


# Dependencies 
from pathlib import Path 
import requests 

# Downloading the Data
DATA_PATH = Path("data")
PATH = DATA_PATH / "MNIST"

PATH.mkdir(parents=True, exist_ok=True)

URL = "https://github.com/pytorch/tutorials/raw/main/_static/"
FILENAME = "mnist.pkl.gz"

if not (PATH / FILENAME).exists():
    content = requests.get(URL + FILENAME).content 
    (PATH / FILENAME).open("wb").write(content)

# Deserializing

import pickle 
import gzip 

with gzip.open((PATH / FILENAME).as_posix(), "rb") as f:
    ((x_train, y_train), (x_valid, y_valid), _) = pickle.load(f, encoding="latin-1")

# PyTorch

import torch 
x_train, y_train, x_valid, y_valid = map(
    torch.tensor, (x_train, y_train, x_valid, y_valid)
)
n, c = x_train.shape

print(x_train, y_train)
print(x_train.shape)
print(y_train.min(), y_train.max())

# -------------------------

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
preds = model(xb) 
preds[0], preds.shape
print(preds[0], preds.shape)
