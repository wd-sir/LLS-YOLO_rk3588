# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""WD custom modules for low-light and small-object feature enhancement."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .conv import Conv

__all__ = "CSPOKM", "CSPOmniKernel", "PENet", "SPDConv"


class DetailProcessingModule(nn.Module):
    """Enhance contextual and edge detail responses on a feature map."""

    def __init__(self, c: int):
        super().__init__()
        self.context = Conv(c, c, 3)
        self.edge = Conv(c, c, 3)
        self.gate = nn.Sequential(nn.Conv2d(c * 2, c, 1, bias=True), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        smooth = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        edge = self.edge(x - smooth)
        context = self.context(x)
        gate = self.gate(torch.cat((context, edge), dim=1))
        return x + (context + edge) * gate


class LowFrequencyEnhancementFilter(nn.Module):
    """Extract and fuse low-frequency components with deterministic multi-scale pooling."""

    def __init__(self, c: int, kernel_sizes: tuple[int, ...] = (3, 5, 7, 9)):
        super().__init__()
        self.kernel_sizes = kernel_sizes
        self.fuse = Conv(c, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        chunks = torch.chunk(x, len(self.kernel_sizes), dim=1)
        y = []
        for feat, k in zip(chunks, self.kernel_sizes):
            y.append(F.avg_pool2d(feat, kernel_size=k, stride=1, padding=k // 2, count_include_pad=False))
        return x + self.fuse(torch.cat(y, dim=1))


class PENet(nn.Module):
    """Pyramid Enhancement Network for early low-light feature enhancement."""

    def __init__(self, c1: int, c2: int | None = None):
        super().__init__()
        c2 = c1 if c2 is None else c2
        self.proj = Conv(c1, c2, 1) if c1 != c2 else nn.Identity()
        self.dpm_high = DetailProcessingModule(c2)
        self.dpm_mid = DetailProcessingModule(c2)
        self.dpm_low = DetailProcessingModule(c2)
        self.lef_high = LowFrequencyEnhancementFilter(c2)
        self.lef_mid = LowFrequencyEnhancementFilter(c2)
        self.lef_low = LowFrequencyEnhancementFilter(c2)
        self.fuse = Conv(c2 * 3, c2, 1)

    @staticmethod
    def _resize(x: torch.Tensor, scale: float) -> torch.Tensor:
        h, w = x.shape[-2:]
        size = (max(int(h * scale), 1), max(int(w * scale), 1))
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        high = self.lef_high(self.dpm_high(x))

        mid_in = self._resize(x, 0.5)
        mid = self.lef_mid(self.dpm_mid(mid_in))
        mid = F.interpolate(mid, size=x.shape[-2:], mode="bilinear", align_corners=False)

        low_in = self._resize(x, 0.25)
        low = self.lef_low(self.dpm_low(low_in))
        low = F.interpolate(low, size=x.shape[-2:], mode="bilinear", align_corners=False)

        return x + self.fuse(torch.cat((high, mid, low), dim=1))


class SPDConv(nn.Module):
    """Space-to-depth downsampling followed by convolution."""

    def __init__(self, c1: int, c2: int, k: int = 3, act: bool = True):
        super().__init__()
        self.conv = Conv(c1 * 4, c2, k, 1, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        if h % 2 or w % 2:
            x = x[..., : h - h % 2, : w - w % 2]
        x = torch.cat(
            (x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]),
            dim=1,
        )
        return self.conv(x)


class OmniKernelModule(nn.Module):
    """Multi-branch omni-kernel block for local, directional, and global context."""

    def __init__(self, c: int, kernel_size: int = 31):
        super().__init__()
        p = kernel_size // 2
        self.local = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.large = nn.Conv2d(c, c, kernel_size, padding=p, groups=c, bias=False)
        self.horizontal = nn.Conv2d(c, c, (1, kernel_size), padding=(0, p), groups=c, bias=False)
        self.vertical = nn.Conv2d(c, c, (kernel_size, 1), padding=(p, 0), groups=c, bias=False)
        self.bn = nn.BatchNorm2d(c)
        self.act = nn.SiLU()
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, c, 1, bias=True),
            nn.Sigmoid(),
        )
        self.point = Conv(c, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.local(x) + self.large(x) + self.horizontal(x) + self.vertical(x)
        y = self.act(self.bn(y)) * self.channel_gate(x)
        return x + self.point(y)


class CSPOKM(nn.Module):
    """CSP wrapper around an Omni-Kernel Module."""

    def __init__(self, c1: int, c2: int | None = None, kernel_size: int = 31, e: float = 0.5):
        super().__init__()
        c2 = c1 if c2 is None else c2
        c_ = max(int(c2 * e), 1)
        self.cv1 = Conv(c1, c_ * 2, 1)
        self.okm = OmniKernelModule(c_, kernel_size)
        self.cv2 = Conv(c_ * 2, c2, 1)
        self.add = c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_okm, x_skip = self.cv1(x).chunk(2, dim=1)
        y = self.cv2(torch.cat((self.okm(x_okm), x_skip), dim=1))
        return x + y if self.add else y


CSPOmniKernel = CSPOKM
