import numpy as np
import matplotlib.pyplot as plt


def plot_fft(signal):

    complex_signal = signal[0] + 1j * signal[1]

    fft = np.fft.fftshift(np.fft.fft(complex_signal))

    magnitude = np.abs(fft)

    plt.figure(figsize=(10,4))

    plt.plot(magnitude)

    plt.title("FFT Spectrum")

    plt.xlabel("Frequency Bin")

    plt.ylabel("Magnitude")

    plt.grid(True)

    plt.show()