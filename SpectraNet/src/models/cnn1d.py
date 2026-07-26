import torch
import torch.nn as nn


class CNN1D(nn.Module):

    """
    Baseline CNN

    Input

    (Batch,2,128)

    Output

    Modulation Classes
    """

    def __init__(self, num_classes=11):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv1d(
                in_channels=2,
                out_channels=64,
                kernel_size=7,
                padding=3
            ),

            nn.BatchNorm1d(64),

            nn.ReLU(inplace=True),

            nn.MaxPool1d(2),

            nn.Conv1d(
                64,
                128,
                kernel_size=5,
                padding=2
            ),

            nn.BatchNorm1d(128),

            nn.ReLU(inplace=True),

            nn.MaxPool1d(2),

            nn.Conv1d(
                128,
                256,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm1d(256),

            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool1d(1)

        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(0.4),

            nn.Linear(256,128),

            nn.ReLU(inplace=True),

            nn.Dropout(0.4),

            nn.Linear(128,num_classes)

        )

    def forward(self,x):

        x=self.features(x)

        x=self.classifier(x)

        return x