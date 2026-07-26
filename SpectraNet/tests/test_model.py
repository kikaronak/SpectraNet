import torch

from src.models.resnet1d import ResNet1D

model = ResNet1D()

x = torch.randn(8,2,128)

y = model(x)

print(y.shape)