import matplotlib.pyplot as plt
import numpy as np


def plot_modulation_distribution(labels):

    unique, counts = np.unique(labels, return_counts=True)

    plt.figure(figsize=(12,5))

    plt.bar(unique, counts)

    plt.title("Modulation Distribution")

    plt.xlabel("Class")

    plt.ylabel("Count")

    plt.show()


def plot_snr_distribution(snr):

    plt.figure(figsize=(10,5))

    plt.hist(snr, bins=20)

    plt.title("SNR Distribution")

    plt.xlabel("SNR")

    plt.ylabel("Count")

    plt.show()