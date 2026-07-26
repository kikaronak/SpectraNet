import matplotlib.pyplot as plt


def plot_constellation(signal):

    I = signal[0]
    Q = signal[1]

    plt.figure(figsize=(6,6))

    plt.scatter(I, Q, s=5)

    plt.title("IQ Constellation")

    plt.xlabel("In Phase")

    plt.ylabel("Quadrature")

    plt.grid(True)

    plt.show()