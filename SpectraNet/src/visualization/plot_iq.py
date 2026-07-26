import matplotlib.pyplot as plt


def plot_iq(signal):

    I = signal[0]
    Q = signal[1]

    fig, ax = plt.subplots(2, 1, figsize=(12,6))

    ax[0].plot(I)
    ax[0].set_title("In-Phase (I)")
    ax[0].set_ylabel("Amplitude")

    ax[1].plot(Q)
    ax[1].set_title("Quadrature (Q)")
    ax[1].set_xlabel("Sample")
    ax[1].set_ylabel("Amplitude")

    plt.tight_layout()
    plt.show()