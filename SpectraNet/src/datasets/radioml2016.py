import pickle
import numpy as np
import torch
from torch.utils.data import Dataset


class RadioML2016(Dataset):
    """
    RadioML2016 Dataset Loader

    Returns:
        signal : Tensor (2,128)
        label  : int
        snr    : int
    """

    def __init__(self, pkl_path, transform=None):

        self.transform = transform

        with open(pkl_path, "rb") as f:
            self.data = pickle.load(f, encoding="latin1")

        self.samples = []

        self.modulations = sorted(list(set(k[0] for k in self.data.keys())))
        self.snrs = sorted(list(set(k[1] for k in self.data.keys())))

        self.label_map = {
            mod: idx
            for idx, mod in enumerate(self.modulations)
        }

        for (mod, snr), signals in self.data.items():

            label = self.label_map[mod]

            for signal in signals:
                self.samples.append((signal, label, snr))

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, idx):

        signal, label, snr = self.samples[idx]

        signal = signal.astype(np.float32)

        if self.transform:
            signal = self.transform(signal)

        return signal, label, snr