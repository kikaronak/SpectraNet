import numpy as np


class NormalizeIQ:
    """
    Normalize IQ samples independently.
    """

    def __call__(self, signal):

        signal = signal.astype(np.float32)

        mean = signal.mean(axis=1, keepdims=True)
        std = signal.std(axis=1, keepdims=True)

        std = np.where(std == 0, 1, std)

        return (signal - mean) / std


class ToTensor:
    def __call__(self, signal):

        import torch

        return torch.tensor(signal, dtype=torch.float32)


class Compose:

    def __init__(self, transforms):

        self.transforms = transforms

    def __call__(self, x):

        for t in self.transforms:
            x = t(x)

        return x