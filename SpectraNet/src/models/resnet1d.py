import torch
import torch.nn as nn

from .se import SEBlock


class BasicBlock(nn.Module):

    expansion = 1

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1,
        reduction=16
    ):

        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm1d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm1d(out_channels)

        self.se = SEBlock(
            out_channels,
            reduction
        )

        self.shortcut = nn.Sequential()

        if stride != 1 or in_channels != out_channels:

            self.shortcut = nn.Sequential(

                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),

                nn.BatchNorm1d(out_channels)

            )

    def forward(self, x):

        identity = self.shortcut(x)

        out = self.conv1(x)

        out = self.bn1(out)

        out = self.relu(out)

        out = self.conv2(out)

        out = self.bn2(out)

        out = self.se(out)

        out += identity

        out = self.relu(out)

        return out

class ResNet1D(nn.Module):

    def __init__(
        self,
        block=BasicBlock,
        layers=[2,2,2,2],
        num_classes=11
    ):

        super().__init__()

        self.inplanes = 64

        self.stem = nn.Sequential(

            nn.Conv1d(
                2,
                64,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False
            ),

            nn.BatchNorm1d(64),

            nn.ReLU(inplace=True),

            nn.MaxPool1d(
                kernel_size=3,
                stride=2,
                padding=1
            )

        )

        self.layer1 = self.make_layer(
            block,
            64,
            layers[0]
        )

        self.layer2 = self.make_layer(
            block,
            128,
            layers[1],
            stride=2
        )

        self.layer3 = self.make_layer(
            block,
            256,
            layers[2],
            stride=2
        )

        self.layer4 = self.make_layer(
            block,
            512,
            layers[3],
            stride=2
        )

        self.pool = nn.AdaptiveAvgPool1d(1)

        self.dropout = nn.Dropout(0.4)

        self.fc = nn.Linear(
            512,
            num_classes
        )

        self.initialize_weights()

    def make_layer(
        self,
        block,
        out_channels,
        blocks,
        stride=1
    ):

        layers = []

        layers.append(

            block(
                self.inplanes,
                out_channels,
                stride
            )

        )

        self.inplanes = out_channels

        for _ in range(1, blocks):

            layers.append(

                block(
                    out_channels,
                    out_channels
                )

            )

        return nn.Sequential(*layers)

    def initialize_weights(self):

        for m in self.modules():

            if isinstance(m, nn.Conv1d):

                nn.init.kaiming_normal_(
                    m.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )

            elif isinstance(
                m,
                nn.BatchNorm1d
            ):

                nn.init.ones_(m.weight)

                nn.init.zeros_(m.bias)

    def forward(self, x):

        x = self.stem(x)

        x = self.layer1(x)

        x = self.layer2(x)

        x = self.layer3(x)

        x = self.layer4(x)

        x = self.pool(x)

        x = torch.flatten(x,1)

        x = self.dropout(x)

        x = self.fc(x)

        return x


