import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


class RFPreprocessor:

    def __init__(self):
        self.encoder = LabelEncoder()

    def normalize(self, x):
        """
        Normalize each IQ sample independently.
        Input shape:
            (N,2,1024)
        """

        mean = np.mean(x, axis=2, keepdims=True)
        std = np.std(x, axis=2, keepdims=True)

        std[std == 0] = 1

        return (x - mean) / std

    def encode_labels(self, labels):

        return self.encoder.fit_transform(labels)

    def split(
            self,
            X,
            y,
            snr,
            train_size=0.7,
            val_size=0.15,
            random_state=42
    ):

        X_train, X_temp, y_train, y_temp, snr_train, snr_temp = train_test_split(
            X,
            y,
            snr,
            train_size=train_size,
            stratify=y,
            random_state=random_state
        )

        val_ratio = val_size / (1 - train_size)

        X_val, X_test, y_val, y_test, snr_val, snr_test = train_test_split(
            X_temp,
            y_temp,
            snr_temp,
            train_size=val_ratio,
            stratify=y_temp,
            random_state=random_state
        )

        return (
            X_train,
            X_val,
            X_test,
            y_train,
            y_val,
            y_test,
            snr_train,
            snr_val,
            snr_test
        )