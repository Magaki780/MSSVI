import torch
import torch.nn as nn
import torch.nn.functional as F


class VecInt(nn.Module):

    def __init__(self, inshape, nsteps):
        super().__init__()

        assert nsteps >= 0, "nsteps should be >= 0, found: %d" % nsteps
        self.nsteps = nsteps
        self.scale = 1.0 / (2 ** self.nsteps)
        self.transformer = SpatialTransformer(inshape)

    def forward(self, vec):
        if self.nsteps == 0:
            return vec

        vec = vec * self.scale
        for _ in range(self.nsteps):
            vec = vec + self.transformer(vec, vec)
        return vec


class SpatialTransformer(nn.Module):

    def __init__(self, size, mode="bilinear"):
        super().__init__()

        self.mode = mode

        vectors = [torch.arange(0, s) for s in size]
        grids = torch.meshgrid(vectors)
        grid = torch.stack(grids)
        grid = torch.unsqueeze(grid, 0)
        grid = grid.type(torch.FloatTensor)
        self.register_buffer("grid", grid)

    def forward(self, src, flow):
        new_locs = self.grid + flow
        shape = flow.shape[2:]

        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

        if len(shape) == 2:
            new_locs = new_locs.permute(0, 2, 3, 1)
            new_locs = new_locs[..., [1, 0]]
        elif len(shape) == 3:
            new_locs = new_locs.permute(0, 2, 3, 4, 1)
            new_locs = new_locs[..., [2, 1, 0]]

        return F.grid_sample(src, new_locs, align_corners=True, mode=self.mode)


class ConvBlock(nn.Module):

    def __init__(self, ndims, in_channels, out_channels, stride=1):
        super().__init__()

        Conv = getattr(nn, "Conv%dd" % ndims)
        self.main = Conv(in_channels, out_channels, 3, stride, 1)
        self.activation = nn.LeakyReLU(0.2)

    def forward(self, x):
        out = self.main(x)
        out = self.activation(out)
        return out


class Unet(nn.Module):

    def __init__(self, inshape, nb_features=None, nb_levels=None, feat_mult=1):
        super().__init__()

        ndims = len(inshape)
        assert ndims in [1, 2, 3], (
            "ndims should be one of 1, 2, or 3. found: %d" % ndims
        )

        if nb_features is None:
            nb_features = ((8, 32, 32, 32), (32, 32, 32, 32, 32, 8, 8))

        if isinstance(nb_features, int):
            if nb_levels is None:
                raise ValueError(
                    "must provide unet nb_levels if nb_features is an integer"
                )
            feats = [
                int(round(nb_features * (feat_mult ** level)))
                for level in range(nb_levels)
            ]
            self.enc_nf = feats[:-1]
            self.dec_nf = list(reversed(feats))
        elif nb_levels is not None:
            raise ValueError("cannot use nb_levels if nb_features is not an integer")
        else:
            self.enc_nf, self.dec_nf = nb_features

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

        prev_nf = 2
        self.downarm = nn.ModuleList()
        for nf in self.enc_nf:
            self.downarm.append(ConvBlock(ndims, prev_nf, nf, stride=2))
            prev_nf = nf

        enc_history = list(reversed(self.enc_nf))
        self.uparm = nn.ModuleList()
        for i, nf in enumerate(self.dec_nf[: len(self.enc_nf)]):
            channels = prev_nf + enc_history[i] if i > 0 else prev_nf
            self.uparm.append(ConvBlock(ndims, channels, nf, stride=1))
            prev_nf = nf

        prev_nf += 2
        self.extras = nn.ModuleList()
        for nf in self.dec_nf[len(self.enc_nf) :]:
            self.extras.append(ConvBlock(ndims, prev_nf, nf, stride=1))
            prev_nf = nf

    def forward(self, x, inject_feats=None):
        x_enc = [x]
        for idx, layer in enumerate(self.downarm):
            h = layer(x_enc[-1])
            if inject_feats is not None and idx in inject_feats:
                inject = inject_feats[idx]
                if inject.shape[2:] != h.shape[2:]:
                    mode = "bilinear" if h.dim() == 4 else "trilinear"
                    inject = F.interpolate(
                        inject,
                        size=h.shape[2:],
                        mode=mode,
                        align_corners=False,
                    )
                h = h + inject
            x_enc.append(h)

        x = x_enc.pop()
        for layer in self.uparm:
            x = layer(x)
            x = self.upsample(x)
            x = torch.cat([x, x_enc.pop()], dim=1)

        for layer in self.extras:
            x = layer(x)

        return x


class DCCAAdapter(nn.Module):

    def __init__(
        self,
        ndims: int,
        out_channels: int,
        hidden_channels: int = None,
        corr_radius: int = 2,
        inject_index: int = 1,
    ):
        super().__init__()

        if ndims not in [2, 3]:
            raise NotImplementedError("DCCAAdapter only supports 2D and 3D inputs")
        if corr_radius < 0:
            raise ValueError("corr_radius must be non-negative")
        if inject_index < 0:
            raise ValueError("inject_index must be non-negative")

        self.ndims = ndims
        self.corr_radius = corr_radius
        self.inject_index = inject_index
        hidden_channels = hidden_channels or max(out_channels // 2, 8)

        Conv = getattr(nn, "Conv%dd" % ndims)

        stem_layers = []
        in_channels = 1
        for _ in range(inject_index + 1):
            stem_layers.append(
                Conv(in_channels, hidden_channels, kernel_size=3, stride=2, padding=1)
            )
            stem_layers.append(nn.LeakyReLU(0.2))
            in_channels = hidden_channels
        self.stem = nn.Sequential(*stem_layers)

        corr_channels = (2 * corr_radius + 1) ** ndims
        self.corr_encoder = nn.Sequential(
            Conv(corr_channels, hidden_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            Conv(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
        )

        self.context_reduce = Conv(3 * hidden_channels, hidden_channels, kernel_size=1)
        self.context_dw1 = Conv(
            hidden_channels,
            hidden_channels,
            kernel_size=5,
            padding=2,
            groups=hidden_channels,
        )
        self.context_dw2 = Conv(
            hidden_channels,
            hidden_channels,
            kernel_size=7,
            padding=9,
            dilation=3,
            groups=hidden_channels,
        )
        self.context_proj = Conv(hidden_channels, hidden_channels, kernel_size=1)
        self.context_refine = nn.Sequential(
            Conv(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
        )

        self.fusion = nn.Sequential(
            Conv(5 * hidden_channels, out_channels, kernel_size=1),
            nn.LeakyReLU(0.2),
            Conv(out_channels, out_channels, kernel_size=3, padding=1),
        )
        self.gamma = nn.Parameter(torch.tensor(0.0))

    def _shift_with_zero_padding(self, x, shifts):
        if len(shifts) != self.ndims:
            raise ValueError("shift dimensionality must match ndims")

        shifted = x.new_zeros(x.shape)
        src_slices = [slice(None), slice(None)]
        dst_slices = [slice(None), slice(None)]

        for shift, size in zip(shifts, x.shape[2:]):
            if abs(shift) >= size:
                return shifted
            if shift > 0:
                src_slices.append(slice(0, size - shift))
                dst_slices.append(slice(shift, size))
            elif shift < 0:
                src_slices.append(slice(-shift, size))
                dst_slices.append(slice(0, size + shift))
            else:
                src_slices.append(slice(0, size))
                dst_slices.append(slice(0, size))

        shifted[tuple(dst_slices)] = x[tuple(src_slices)]
        return shifted

    def _correlation_volume(self, f0, f1):
        f0n = F.normalize(f0, dim=1)
        f1n = F.normalize(f1, dim=1)
        radius = self.corr_radius
        corrs = []

        if self.ndims == 2:
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    shifted = self._shift_with_zero_padding(f1n, (dy, dx))
                    corrs.append(torch.sum(f0n * shifted, dim=1, keepdim=True))
        else:
            for dz in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    for dx in range(-radius, radius + 1):
                        shifted = self._shift_with_zero_padding(f1n, (dz, dy, dx))
                        corrs.append(torch.sum(f0n * shifted, dim=1, keepdim=True))

        return torch.cat(corrs, dim=1)

    def forward(self, i0, i1):
        f0 = self.stem(i0)
        f1 = self.stem(i1)

        corr_volume = self._correlation_volume(f0, f1)
        corr_feat = self.corr_encoder(corr_volume)

        context_in = torch.cat([f0, f1, torch.abs(f0 - f1)], dim=1)
        context_x = self.context_reduce(context_in)
        attn = self.context_dw1(context_x)
        attn = self.context_dw2(attn)
        attn = self.context_proj(attn)
        ctx_feat = context_x * torch.sigmoid(attn)
        ctx_feat = self.context_refine(ctx_feat)

        fusion_in = torch.cat(
            [f0, f1, torch.abs(f0 - f1), corr_feat, ctx_feat],
            dim=1,
        )
        fused_feat = self.fusion(fusion_in)
        return self.gamma * fused_feat


class VoxelMorph(nn.Module):

    def __init__(
        self,
        inshape,
        nb_unet_features=((16, 32, 32, 32), (32, 32, 32, 32, 32, 16, 16)),
        nb_unet_levels=None,
        unet_feat_mult=1,
        use_probs=False,
        int_steps=7,
        use_dcca: bool = True,
        dcca_inject_index: int = 1,
        dcca_corr_radius: int = 2,
        dcca_hidden_channels: int = None,
    ):
        super().__init__()

        ndims = len(inshape)
        assert ndims in [1, 2, 3], (
            "ndims should be one of 1, 2, or 3. found: %d" % ndims
        )
        if use_dcca and ndims == 1:
            raise NotImplementedError("DCCA is only supported for 2D and 3D inputs")

        self.unet_model = Unet(
            inshape,
            nb_features=nb_unet_features,
            nb_levels=nb_unet_levels,
            feat_mult=unet_feat_mult,
        )

        Conv = getattr(nn, "Conv%dd" % ndims)
        self.flow = Conv(
            self.unet_model.dec_nf[-1], ndims * 2, kernel_size=3, padding=1
        )
        self.flow.weight = nn.Parameter(torch.randn_like(self.flow.weight) * 1e-5)
        self.flow.bias = nn.Parameter(torch.zeros_like(self.flow.bias))

        self.transformer = SpatialTransformer(inshape)

        self.int_steps = int_steps
        if self.int_steps > 0:
            self.integrate = VecInt(inshape, int_steps)

        if use_probs:
            raise NotImplementedError(
                "Flow variance has not been implemented in pytorch - set use_probs to False"
            )

        enc_len = len(self.unet_model.enc_nf)
        if use_dcca and enc_len > 0:
            if dcca_inject_index < 0 or dcca_inject_index >= enc_len:
                dcca_inject_index = min(1, enc_len - 1)
            self.dcca_inject_index = dcca_inject_index
            inject_ch = self.unet_model.enc_nf[self.dcca_inject_index]
            self.dcca = DCCAAdapter(
                ndims=ndims,
                out_channels=inject_ch,
                hidden_channels=dcca_hidden_channels,
                corr_radius=dcca_corr_radius,
                inject_index=self.dcca_inject_index,
            )
        else:
            self.dcca_inject_index = None
            self.dcca = None

    def forward(self, i0_i1: torch.Tensor):
        i0 = i0_i1[:, 0:1, ...]
        i1 = i0_i1[:, 1:2, ...]

        inject_feats = None
        if self.dcca is not None:
            dcca_feat = self.dcca(i0, i1)
            inject_feats = {self.dcca_inject_index: dcca_feat}

        feat = self.unet_model(i0_i1, inject_feats=inject_feats)
        velocity_field = self.flow(feat)

        ndims = velocity_field.shape[1] // 2
        vel_0_1 = velocity_field[:, :ndims, ...]
        vel_1_0 = velocity_field[:, ndims:, ...]

        if self.int_steps > 0:
            flow_0_1 = self.integrate(vel_0_1)
            flow_1_0 = self.integrate(vel_1_0)
        else:
            flow_0_1 = vel_0_1
            flow_1_0 = vel_1_0

        i_0_1 = self.transformer(i0, flow_0_1)
        i_1_0 = self.transformer(i1, flow_1_0)

        return i_0_1, i_1_0, flow_0_1, flow_1_0


if __name__ == "__main__":
    for inshape in [(64, 64), (16, 16, 16)]:
        model = VoxelMorph(inshape=inshape, use_dcca=True, int_steps=1)
        x = torch.randn(1, 2, *inshape)
        y0, y1, f01, f10 = model(x)
        assert y0.shape == x[:, 0:1, ...].shape
        assert y1.shape == x[:, 1:2, ...].shape
        assert f01.shape[1] == len(inshape)
        assert f10.shape[1] == len(inshape)
        assert f01.shape[2:] == inshape
        assert f10.shape[2:] == inshape
