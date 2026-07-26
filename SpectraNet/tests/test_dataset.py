from src.datasets import RadioML2018
from src.datasets.transforms import *

dataset = RadioML2018(
    "data/raw/RML2018.01A/GOLD_XYZ_OSC.0001_1024.hdf5",
    transform=Compose([
        NormalizeIQ(),
        ToTensor()
    ])
)

print(len(dataset))

signal, label, snr = dataset[0]

print(signal.shape)
print(label)
print(snr)
