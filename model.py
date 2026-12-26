import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    # two convolutions in a row, used in every step of the U-Net
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.layers(x)


class UNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=4, base=16):
        super().__init__()
        self.pool = nn.MaxPool2d(2)

        # going down
        self.down1 = DoubleConv(in_channels, base)
        self.down2 = DoubleConv(base, base * 2)
        self.down3 = DoubleConv(base * 2, base * 4)
        self.middle = DoubleConv(base * 4, base * 8)

        # going up
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.conv3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.conv2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.conv1 = DoubleConv(base * 2, base)

        # last layer: one score per class for every pixel
        self.out = nn.Conv2d(base, num_classes, 1)

    def forward(self, x):
        d1 = self.down1(x)              # 256 x 256
        d2 = self.down2(self.pool(d1))  # 128 x 128
        d3 = self.down3(self.pool(d2))  # 64 x 64
        m = self.middle(self.pool(d3))  # 32 x 32

        u3 = self.up3(m)                # back to 64 x 64
        u3 = self.conv3(torch.cat([u3, d3], dim=1))   # skip connection
        u2 = self.up2(u3)               # 128 x 128
        u2 = self.conv2(torch.cat([u2, d2], dim=1))   # skip connection
        u1 = self.up1(u2)               # 256 x 256
        u1 = self.conv1(torch.cat([u1, d1], dim=1))   # skip connection

        return self.out(u1)
