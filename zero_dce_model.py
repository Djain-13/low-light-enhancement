"""
DCE-Net: the architecture behind Zero-DCE (Zero-Reference Deep Curve Estimation).

Instead of directly predicting an enhanced image, this network predicts a set
of pixel-wise curve parameter maps, which are then applied iteratively to the
input image to brighten it -- similar to how an artist applies tonal curve
adjustments, but learned and applied per-pixel.

Architecture: a 7-layer CNN with symmetric skip connections (concatenation,
not addition). No pooling/downsampling -- output stays the same resolution
as input throughout, since curve estimation needs pixel-level precision.

Reference: Guo et al., "Zero-Reference Deep Curve Estimation for Low-Light
Image Enhancement", CVPR 2020.
"""

import torch
import torch.nn as nn


class DCENet(nn.Module):
    def __init__(self, num_filters: int = 32):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)

        # Symmetric encoder-ish structure, but no downsampling -- just
        # channel-wise feature extraction at full resolution.
        self.conv1 = nn.Conv2d(3, num_filters, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(num_filters, num_filters, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(num_filters, num_filters, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(num_filters, num_filters, kernel_size=3, stride=1, padding=1)

        # Skip connections concatenate features from earlier layers
        self.conv5 = nn.Conv2d(num_filters * 2, num_filters, kernel_size=3, stride=1, padding=1)
        self.conv6 = nn.Conv2d(num_filters * 2, num_filters, kernel_size=3, stride=1, padding=1)

        # Output: 24 channels = 8 enhancement iterations x 3 RGB channels
        self.conv7 = nn.Conv2d(num_filters * 2, 24, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x1 = self.relu(self.conv1(x))
        x2 = self.relu(self.conv2(x1))
        x3 = self.relu(self.conv3(x2))
        x4 = self.relu(self.conv4(x3))

        x5 = self.relu(self.conv5(torch.cat([x3, x4], dim=1)))
        x6 = self.relu(self.conv6(torch.cat([x2, x5], dim=1)))

        # tanh bounds curve parameters to [-1, 1], as per the original paper
        curve_params = torch.tanh(self.conv7(torch.cat([x1, x6], dim=1)))

        # Split into 8 sets of 3-channel (RGB) curve parameter maps
        r1, r2, r3, r4, r5, r6, r7, r8 = torch.split(curve_params, 3, dim=1)

        # Apply the quadratic enhancement curve iteratively:
        # LE(x) = x + A * (x^2 - x)
        # Each iteration refines the brightness/contrast a bit further.
        x = x + r1 * (torch.pow(x, 2) - x)
        x = x + r2 * (torch.pow(x, 2) - x)
        x = x + r3 * (torch.pow(x, 2) - x)
        enhanced_stage1 = x + r4 * (torch.pow(x, 2) - x)  # intermediate result (used by one loss term)

        x = enhanced_stage1 + r5 * (torch.pow(enhanced_stage1, 2) - enhanced_stage1)
        x = x + r6 * (torch.pow(x, 2) - x)
        x = x + r7 * (torch.pow(x, 2) - x)
        enhanced_final = x + r8 * (torch.pow(x, 2) - x)

        # All curve parameters concatenated, needed for the smoothness loss
        all_curve_params = torch.cat([r1, r2, r3, r4, r5, r6, r7, r8], dim=1)

        return enhanced_stage1, enhanced_final, all_curve_params
