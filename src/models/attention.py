"""Attention blocks used as controls for GDA (Table 4 of the manuscript).

The user representation is a $d$-dimensional vector.  To apply the vision
attention mechanisms without changing the backbone, the vector is viewed as a
$C \times H \times W$ feature map (d = C*H*W, with C = 4 and H = W = sqrt(d/C)
for d = 16), the attention is applied on that map, and the result is flattened
back.  This is the standard way of porting these blocks to a vector-valued
embedding, and it keeps the parameter budget of the same order as GDA so that
the comparison isolates the mechanism.

SEBlock    : squeeze-and-excitation over the channel dimension.
CA         : coordinate attention (Hou et al., CVPR 2021), pooling along the two
             spatial axes separately.
CBAM       : convolutional block attention module (Woo et al., ECCV 2018),
             channel attention followed by spatial attention.
MHABlock   : multi-head self-attention with a residual connection.
IdentityGate: no attention, returns the input unchanged.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _shape(dim: int):
    """Factorise dim into (C, H, W) with C = 4 when possible."""
    for c in (4, 2, 1):
        if dim % c == 0:
            hw = dim // c
            h = int(math.isqrt(hw))
            while h > 1 and hw % h:
                h -= 1
            w = hw // h
            if h * w == hw:
                return c, h, w
    return 1, 1, dim


class SEBlock(nn.Module):
    """Squeeze-and-excitation: channel-wise gate from global statistics."""

    def __init__(self, dim: int, reduction: int = 4):
        super().__init__()
        hidden = max(4, dim // reduction)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.mean(dim=1)
        s = x.mean(dim=0, keepdim=True)
        w = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * w


class CA(nn.Module):
    """Coordinate attention for a vector-valued embedding.

    The embedding is reshaped to C x H x W, pooled along W and along H to give
    two per-axis descriptors, and the two sigmoid gates are applied to the map.
    """

    def __init__(self, dim: int, reduction: int = 4):
        super().__init__()
        self.dim = dim
        self.c, self.h, self.w = _shape(dim)
        hidden = max(4, (self.c * self.h * self.w) // reduction)
        self.conv1 = nn.Conv2d(self.c, hidden, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(hidden)
        self.conv_h = nn.Conv2d(hidden, self.c, kernel_size=1, bias=False)
        self.conv_w = nn.Conv2d(hidden, self.c, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.mean(dim=1)
        b = x.shape[0]
        m = x.view(b, self.c, self.h, self.w)
        x_h = m.mean(dim=3, keepdim=True)                 # B,C,H,1
        x_w = m.mean(dim=2, keepdim=True).transpose(2, 3)  # B,C,W,1
        y = torch.cat([x_h, x_w], dim=2)                  # B,C,H+W,1
        y = torch.relu(self.bn(self.conv1(y)))
        h_gate, w_gate = torch.split(y, [self.h, self.w], dim=2)
        h_gate = torch.sigmoid(self.conv_h(h_gate))           # B,C,H,1
        w_gate = torch.sigmoid(self.conv_w(w_gate)).transpose(2, 3)  # B,C,1,W
        out = m * h_gate * w_gate
        return out.reshape(b, self.dim)


class CBAM(nn.Module):
    """CBAM: channel attention followed by spatial attention."""

    def __init__(self, dim: int, reduction: int = 4, kernel_size: int = 7):
        super().__init__()
        self.dim = dim
        self.c, self.h, self.w = _shape(dim)
        hidden = max(4, self.c // reduction)
        self.mlp1 = nn.Conv2d(self.c, hidden, 1, bias=False)
        self.mlp2 = nn.Conv2d(hidden, self.c, 1, bias=False)
        pad = kernel_size // 2
        self.spatial = nn.Conv2d(2, 1, kernel_size, padding=pad, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.mean(dim=1)
        b = x.shape[0]
        m = x.view(b, self.c, self.h, self.w)
        avg = F.adaptive_avg_pool2d(m, 1)
        mx = F.adaptive_max_pool2d(m, 1)
        ch = torch.sigmoid(self.mlp2(F.relu(self.mlp1(avg))) +
                           self.mlp2(F.relu(self.mlp1(mx))))
        m = m * ch
        sp_in = torch.cat([m.mean(dim=1, keepdim=True), m.max(dim=1, keepdim=True)[0]], dim=1)
        sp = torch.sigmoid(self.spatial(sp_in))
        out = m * sp
        return out.reshape(b, self.dim)


class MHABlock(nn.Module):
    """Multi-head self-attention over a single feature vector."""

    def __init__(self, dim: int, heads: int = 2):
        super().__init__()
        heads = max(1, min(heads, dim))
        while dim % heads:
            heads -= 1
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.mean(dim=1)
        h = x.unsqueeze(1)
        out, _ = self.attn(h, h, h, need_weights=False)
        return self.norm(x + out.squeeze(1))



class _TRConv(nn.Module):
    """Conv + optional BN/ReLU used inside the triplet attention gates."""

    def __init__(self, in_ch: int, out_ch: int, k: int, bn: bool = True,
                 relu: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride=1, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm2d(out_ch) if bn else None
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


class _TripletAttention(nn.Module):
    """Rotate to attend: convolutional triplet attention (Misra et al., 2021).

    Three branches interact the channel dimension with the two spatial axes;
    each branch compresses the channels with a max/mean ("Z") pool, learns a
    single-channel gate with a 7x7 convolution and multiplies it back.  The three
    branches are averaged.
    """

    def __init__(self, k: int = 7):
        super().__init__()
        self.gate_h = nn.Sequential(nn.Conv2d(2, 1, k, padding=k // 2, bias=False))
        self.gate_w = nn.Sequential(nn.Conv2d(2, 1, k, padding=k // 2, bias=False))
        self.gate_c = nn.Sequential(nn.Conv2d(2, 1, k, padding=k // 2, bias=False))

    @staticmethod
    def _zpool(x):
        return torch.cat([x.max(dim=1, keepdim=True)[0], x.mean(dim=1, keepdim=True)], dim=1)

    def forward_map(self, x):
        # branch 1: rotate so that H and C are swapped
        p1 = x.permute(0, 2, 1, 3).contiguous()
        o1 = p1 * torch.sigmoid(self.gate_h(self._zpool(p1)))
        o1 = o1.permute(0, 2, 1, 3).contiguous()
        # branch 2: rotate so that W and C are swapped
        p2 = x.permute(0, 3, 2, 1).contiguous()
        o2 = p2 * torch.sigmoid(self.gate_w(self._zpool(p2)))
        o2 = o2.permute(0, 3, 2, 1).contiguous()
        # branch 3: channel-spatial gate without rotation
        o3 = x * torch.sigmoid(self.gate_c(self._zpool(x)))
        return (o1 + o2 + o3) / 3.0


class TA(nn.Module):
    """Triplet attention adapted to a vector-valued embedding."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.c, self.h, self.w = _shape(dim)
        self.block = _TripletAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.mean(dim=1)
        b = x.shape[0]
        m = x.view(b, self.c, self.h, self.w)
        out = self.block.forward_map(m)
        return out.reshape(b, self.dim)


class IdentityGate(nn.Module):
    """No attention: returns the input unchanged (the 'none' control)."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x