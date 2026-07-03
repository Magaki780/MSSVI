import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal
import numpy as np

class SEBlock(nn.Module):

    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1, 1)
        return x * y.expand_as(x)

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):

    B, D, H, W, C = x.shape
    x = x.view(B, D // window_size[0], window_size[0], H // window_size[1], window_size[1], W // window_size[2],
               window_size[2], C)
    windows = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, window_size[0] * window_size[1] * window_size[2],
                                                                  C)
    return windows


def window_reverse(windows, window_size, D, H, W):
    
    B = int(windows.shape[0] / (D * H * W / window_size[0] / window_size[1] / window_size[2]))
    x = windows.view(B, D // window_size[0], H // window_size[1], W // window_size[2], window_size[0], window_size[1],
                     window_size[2], -1)
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(B, D, H, W, -1)
    return x


class WindowAttention3D(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # (d, h, w)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        if mask is not None:
            pass

        attn = self.softmax(attn)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinTransformerBlock3D(nn.Module):
    def __init__(self, dim, num_heads, window_size=(4, 4, 4), shift_size=(0, 0, 0), mlp_ratio=4., drop=0.,
                 attn_drop=0.):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention3D(dim, window_size=window_size, num_heads=num_heads, attn_drop=attn_drop,
                                      proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=nn.GELU, drop=drop)

    def forward(self, x):
        
        B, C, D, H, W = x.shape
        x = x.permute(0, 2, 3, 4, 1)  
        shortcut = x

        x = self.norm1(x)

        if self.shift_size[0] > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size[0], -self.shift_size[1], -self.shift_size[2]),
                                   dims=(1, 2, 3))
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size)  # nW*B, window_size^3, C

        attn_windows = self.attn(x_windows)

        shifted_x = window_reverse(attn_windows, self.window_size, D, H, W)

        if self.shift_size[0] > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size[0], self.shift_size[1], self.shift_size[2]),
                           dims=(1, 2, 3))
        else:
            x = shifted_x

        x = shortcut + x

        x = x + self.mlp(self.norm2(x))

        x = x.permute(0, 4, 1, 2, 3)  # -> B, C, D, H, W
        return x


class ConvBlockSE(nn.Module):

    def __init__(self, ndims, in_channels, out_channels, stride=1):
        super().__init__()
        Conv = getattr(nn, 'Conv%dd' % ndims)
        self.conv = Conv(in_channels, out_channels, 3, stride, 1)
        self.activation = nn.LeakyReLU(0.2)
        # Innovation: Adding SE Block here
        self.se = SEBlock(out_channels)

    def forward(self, x):
        out = self.conv(x)
        out = self.activation(out)
        out = self.se(out)  # Channel Attention
        return out


class Unet3D_Swin_Hybrid(nn.Module):
    def __init__(self, inshape, nb_features=None, add_dim=(4, 8, 16)):
        super().__init__()

        ndims = len(inshape)

        if nb_features is None:
            nb_features = ((16, 32, 64), (64, 64, 64, 32, 16, 16))

        self.enc_nf, self.dec_nf = nb_features
        self.add_dim = add_dim
        extra_nf, prev_nf = 1, 1

        self.upsample = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=True)
        self.downarm = nn.ModuleList()
        for i, nf in enumerate(self.enc_nf):
            if i == 0:
                self.downarm.append(ConvBlockSE(ndims, prev_nf, nf, stride=1))
            else:
                self.downarm.append(ConvBlockSE(ndims, prev_nf, nf, stride=2))
            prev_nf = nf + (self.add_dim[i] * 2)

        bottleneck_dim = prev_nf
        self.swin_block1 = SwinTransformerBlock3D(dim=bottleneck_dim, num_heads=8, window_size=(4, 4, 4),
                                                  shift_size=(0, 0, 0))
        self.swin_block2 = SwinTransformerBlock3D(dim=bottleneck_dim, num_heads=8, window_size=(4, 4, 4),
                                                  shift_size=(2, 2, 2))

        print(f"Initialized Swin-Hybrid Bottleneck. Dim: {bottleneck_dim}, Heads: 8")

        enc_history = list(reversed(self.enc_nf))
        add_dim_history = list(reversed(self.add_dim))
        self.uparm = nn.ModuleList()

        for i, nf in enumerate(self.dec_nf[: len(self.enc_nf)]):
            channels = (
                prev_nf + enc_history[i] + (add_dim_history[i] * 2)
                if i > 0
                else prev_nf
            )
            self.uparm.append(ConvBlockSE(ndims, channels, nf, stride=1))
            prev_nf = nf

        prev_nf += extra_nf
        self.extras = nn.ModuleList()
        for nf in self.dec_nf[len(self.enc_nf):]:
            self.extras.append(ConvBlockSE(ndims, prev_nf, nf, stride=1))
            prev_nf = nf

        Conv = getattr(nn, "Conv%dd" % ndims)
        self.last_layer = Conv(self.dec_nf[-1], 1, kernel_size=3, padding=1)
        self.last_layer.weight = nn.Parameter(Normal(0, 1e-5).sample(self.last_layer.weight.shape))
        self.last_layer.bias = nn.Parameter(torch.zeros(self.last_layer.bias.shape))

    def forward(self, x, feat_list_1, feat_list_2):
        x_enc = [x]
        for idx, layer in enumerate(self.downarm):
            h = layer(x_enc[-1])
            h_fused = torch.cat([h, feat_list_1[idx], feat_list_2[idx]], dim=1)
            x_enc.append(h_fused)

        x_deep = x_enc.pop()

        D, H, W = x_deep.shape[2:]
        pad_d = (4 - D % 4) % 4
        pad_h = (4 - H % 4) % 4
        pad_w = (4 - W % 4) % 4
        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            x_deep = F.pad(x_deep, (0, pad_w, 0, pad_h, 0, pad_d))

        x_deep_trans = self.swin_block1(x_deep)
        x_deep_trans = self.swin_block2(x_deep_trans)

        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            x_deep_trans = x_deep_trans[:, :, :D, :H, :W]

        x = x_deep_trans

        for idx, layer in enumerate(self.uparm):
            x = layer(x)
            if idx != len(self.uparm) - 1:
                x = self.upsample(x)

            skip_feat = x_enc.pop()
            if x.shape[2:] != skip_feat.shape[2:]:
                x = F.interpolate(x, size=skip_feat.shape[2:], mode='trilinear', align_corners=True)

            x = torch.cat([x, skip_feat], dim=1)

        for layer in self.extras:
            x = layer(x)

        x = self.last_layer(x)

        return x