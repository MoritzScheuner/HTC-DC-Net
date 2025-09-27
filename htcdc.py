import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

# =============================================================================
# Chamfer-Distance: nutzt pytorch3d wenn verfügbar, sonst reines PyTorch-Fallback
# =============================================================================
try:
    from pytorch3d.loss import chamfer_distance as _p3d_chamfer_distance
    _HAS_P3D = True
except Exception:
    _HAS_P3D = False
    _p3d_chamfer_distance = None


def _validate_reductions(batch_reduction, point_reduction):
    if batch_reduction not in (None, "mean", "sum"):
        raise ValueError('batch_reduction must be one of ["mean","sum"] or None')
    if point_reduction not in ("mean", "sum"):
        raise ValueError('point_reduction must be one of ["mean","sum"]')


def chamfer_distance_safe(
    x: torch.Tensor,
    y: torch.Tensor,
    x_lengths: torch.Tensor | None = None,
    y_lengths: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    batch_reduction: str | None = "mean",
    point_reduction: str = "mean",
    chunk_points: int = 32768,
):
    """
    Drop-in replacement for pytorch3d.loss.chamfer_distance (distances only).
    Matches PyTorch3D reductions & masking. Falls back to chunked cdist to avoid OOM.

    Args:
        x: (N, P1, D)
        y: (N, P2, D)
        x_lengths, y_lengths: (N,) valid counts; padded rows are ignored
        weights: (N,) optional non-negative per-batch weights
        batch_reduction: "mean" | "sum" | None
        point_reduction: "mean" | "sum"  (per-cloud reduction)
        chunk_points: chunk size along the *other* cloud when computing cdist

    Returns:
        (chamfer_distance, None)  # normals are not handled in the fallback
    """
    _validate_reductions(batch_reduction, point_reduction)

    if _HAS_P3D:
        return _p3d_chamfer_distance(
            x, y,
            x_lengths=x_lengths, y_lengths=y_lengths,
            x_normals=None, y_normals=None,
            weights=weights,
            batch_reduction=batch_reduction,
            point_reduction=point_reduction,
        )

    # ---------- Fallback path (no PyTorch3D) ----------
    if x.ndim != 3 or y.ndim != 3:
        raise ValueError("x and y must be 3D tensors of shape (N, P, D)")
    N, P1, D = x.shape
    _, P2, Dy = y.shape
    if Dy != D:
        raise ValueError("x and y must have the same feature dimension")

    device = x.device
    if x_lengths is None:
        x_lengths = torch.full((N,), P1, dtype=torch.long, device=device)
    if y_lengths is None:
        y_lengths = torch.full((N,), P2, dtype=torch.long, device=device)

    # Masks: True where padded (invalid)
    x_pad = torch.arange(P1, device=device)[None] >= x_lengths[:, None]  # (N,P1)
    y_pad = torch.arange(P2, device=device)[None] >= y_lengths[:, None]  # (N,P2)

    def _minsq_dists(A, B, B_lengths):
        """
        For each point in A, get min squared distance to points in B.
        Chunk over B to save memory.
        A: (N, Pa, D), B: (N, Pb, D) -> (N, Pa)
        """
        N, Pa, _ = A.shape
        Pb = B.shape[1]
        out = torch.full((N, Pa), float("inf"), device=A.device, dtype=A.dtype)

        for start in range(0, Pb, chunk_points):
            end = min(start + chunk_points, Pb)
            Bc = B[:, start:end, :]  # (N, Cb, D)
            d = torch.cdist(A, Bc, p=2) ** 2  # (N, Pa, Cb), squared like PyTorch3D

            # mask padded B rows to +inf before min
            bmask = (torch.arange(start, end, device=device)[None] >= B_lengths[:, None])  # (N,Cb)
            if bmask.any():
                d = torch.where(bmask.unsqueeze(1), torch.full_like(d, float("inf")), d)

            out = torch.minimum(out, d.min(dim=2).values)
            del d, Bc

        # If Pb==0 for some batch (length 0), keep zeros so later reductions ignore them.
        out = torch.where(torch.isinf(out), torch.zeros_like(out), out)
        return out  # (N,Pa)

    # Dists both ways
    cham_x = _minsq_dists(x, y, y_lengths)  # (N,P1)
    cham_y = _minsq_dists(y, x, x_lengths)  # (N,P2)

    # Zero-out invalid (padded) rows
    cham_x = cham_x.clone(); cham_x[x_pad] = 0.0
    cham_y = cham_y.clone(); cham_y[y_pad] = 0.0

    # Optional per-batch weights (validate like PyTorch3D)
    if weights is not None:
        if weights.shape != (N,):
            raise ValueError("weights must have shape (N,)")
        if (weights < 0).any():
            raise ValueError("weights cannot be negative")
        if weights.sum() == 0:  # exact short-circuit
            zero = (x.sum((1, 2)) * weights).sum() * 0.0
            return zero, zero
        w = weights.view(N, 1)
        cham_x = cham_x * w
        cham_y = cham_y * w

    # Point reduction (per cloud)
    cham_x = cham_x.sum(dim=1)  # (N,)
    cham_y = cham_y.sum(dim=1)  # (N,)
    if point_reduction == "mean":
        cham_x = cham_x / x_lengths.clamp_min(1)
        cham_y = cham_y / y_lengths.clamp_min(1)

    # Batch reduction
    if batch_reduction is not None:
        cham_x = cham_x.sum()
        cham_y = cham_y.sum()
        if batch_reduction == "mean":
            denom = weights.sum() if (weights is not None) else torch.tensor(N, device=device, dtype=cham_x.dtype)
            cham_x = cham_x / denom
            cham_y = cham_y / denom

    return cham_x + cham_y, None


# =============================================================================
# Interne Imports (ohne relative Punkte)
# =============================================================================
from parts.miniViT import mViT, mViTHTC
from basenets import BaseHeightPredictor
from parts.losses import bg_loss, gaussian_loss, laplace_loss, uniform_loss, dirac_loss
from parts.unet import Up, Down, DoubleConv, OutConv


# =============================================================================
# U-Net (Alternative Backbone)
# =============================================================================
class _UNet(nn.Module):
    def __init__(self, num_classes, fusion_mode):
        super(_UNet, self).__init__()
        self.n_channels = 3
        self.bilinear = True
        self.fusion_mode = fusion_mode

        self.inc = DoubleConv(self.n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if self.bilinear else 3
        self.down4 = Down(512, 1024 // factor)
        self.up1 = Up(1024, 512 // factor, self.bilinear)
        self.up2 = Up(512, 256 // factor, self.bilinear)
        self.up3 = Up(256, 128 // factor, self.bilinear)
        self.up4 = Up(128, 64, self.bilinear)
        self.out = OutConv(64, num_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x_o1 = self.up1(x5, x4)
        x_o2 = self.up2(x_o1, x3)
        x_o3 = self.up3(x_o2, x2)
        x_o4 = self.up4(x_o3, x1)
        out = self.out(x_o4)
        if self.fusion_mode == 'single':
            return [out]
        elif self.fusion_mode == 'first':
            return [x_o2, x_o3, out]
        elif self.fusion_mode == 'second':
            return [x_o2, x_o4, out]
        elif self.fusion_mode == 'third':
            return [x_o2, x_o3, x_o4, out]
        elif self.fusion_mode == 'last':
            return [x_o3, x_o4, out]
        else:
            raise NotImplementedError


# =============================================================================
# Decoder für EfficientNet-Features
# =============================================================================
class UpSampleBN(nn.Module):
    def __init__(self, skip_input, output_features):
        super(UpSampleBN, self).__init__()
        self._net = nn.Sequential(
            nn.Conv2d(skip_input, output_features, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(output_features),
            nn.LeakyReLU(),
            nn.Conv2d(output_features, output_features, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(output_features),
            nn.LeakyReLU()
        )

    def forward(self, x, concat_with):
        up_x = F.interpolate(x, size=[concat_with.size(2), concat_with.size(3)], mode='bilinear', align_corners=True)
        f = torch.cat([up_x, concat_with], dim=1)
        return self._net(f)


class DecoderBN(nn.Module):
    def __init__(self, num_features=2048, num_classes=1, ind=5, original_size=False, fusion_mode='normal'):
        super(DecoderBN, self).__init__()
        self.original_size = original_size
        self.fusion_mode = fusion_mode
        bottleneck_features_list = [1280, 1280, 1408, 1536, 1792, 2048, 2304, 2560]
        up1_features_list = [112, 112, 120, 136, 160, 176, 200, 224]
        up2_features_list = [40, 40, 48, 48, 56, 64, 72, 80]
        up3_features_list = [24, 24, 24, 32, 32, 40, 40, 48]
        up4_features_list = [16, 16, 16, 24, 24, 24, 32, 32]
        features = int(num_features)

        self.conv2 = nn.Conv2d(bottleneck_features_list[ind], features, kernel_size=1, stride=1)

        self.up1 = UpSampleBN(skip_input=features // 1 + up1_features_list[ind], output_features=features // 2)
        self.up2 = UpSampleBN(skip_input=features // 2 + up2_features_list[ind], output_features=features // 4)
        self.up3 = UpSampleBN(skip_input=features // 4 + up3_features_list[ind], output_features=features // 8)
        self.up4 = UpSampleBN(skip_input=features // 8 + up4_features_list[ind], output_features=features // 16)
        self.conv3 = nn.Conv2d(features // 16, num_classes, kernel_size=3, stride=1, padding=1)

    def forward(self, features):
        x_block0, x_block1, x_block2, x_block3, x_block4 = features[4], features[5], features[6], features[8], features[11]
        x_d0 = self.conv2(x_block4)
        x_d1 = self.up1(x_d0, x_block3)
        x_d2 = self.up2(x_d1, x_block2)
        x_d3 = self.up3(x_d2, x_block1)
        x_d4 = self.up4(x_d3, x_block0)
        out = self.conv3(x_d4)
        if self.fusion_mode == 'single':
            return [out]
        elif self.fusion_mode == 'first':
            return [x_d2, x_d3, out]
        elif self.fusion_mode == 'second':
            return [x_d2, x_d4, out]
        elif self.fusion_mode == 'third':
            return [x_d2, x_d3, x_d4, out]
        elif self.fusion_mode == 'last':
            return [x_d3, x_d4, out]
        else:
            raise NotImplementedError


class Encoder(nn.Module):
    def __init__(self, backend):
        super(Encoder, self).__init__()
        self.original_model = backend

    def forward(self, x):
        features = [x]
        for k, v in self.original_model._modules.items():
            if (k == 'blocks') | (k == 'features'):
                for _, vi in v._modules.items():
                    features.append(vi(features[-1]))
            else:
                features.append(v(features[-1]))
        return features


# =============================================================================
# Hauptmodell
# =============================================================================
class MultiLevelUnetAdaptiveBins(nn.Module):
    def __init__(self, backend, n_bins=256, min_val=1e-8, max_val=309, backbone_name='efficientnetb5',
                 adanum=False, head_tail_cut=False, earlier=False, fusion_mode='normal', patch_size=4):
        super(MultiLevelUnetAdaptiveBins, self).__init__()
        self.head_tail_cut = head_tail_cut
        self.earlier = earlier
        self.fusion_mode = fusion_mode
        self.patch_size = patch_size

        self.max_val, self.min_val = max_val, min_val
        if self.fusion_mode == 'single':
            feature_channels = [128]
            n_query_channels = [128]
            conv_out_channels = [n_bins]
        elif self.fusion_mode == 'first':
            feature_channels = [512, 256, 128]
            n_query_channels = [16, 32, 128]
            conv_out_channels = [32, 64, n_bins]
        elif self.fusion_mode == 'second':
            feature_channels = [512, 128, 128]
            n_query_channels = [16, n_bins, n_bins]
            conv_out_channels = [32, n_bins, n_bins]
        elif self.fusion_mode == 'third':
            feature_channels = [512, 256, 128, 128]
            n_query_channels = [16, 32, n_bins, n_bins]
            conv_out_channels = [32, 64, n_bins, n_bins]
        elif self.fusion_mode == 'last':
            feature_channels = [256, 128, 128]
            n_query_channels = [32, 128, 128]
            conv_out_channels = [64, n_bins, n_bins]
        else:
            raise NotImplementedError

        if backbone_name == "unet":
            feature_channels = [128, 64, 64, 128]
            n_query_channels = [16, 32, n_bins, n_bins]
            conv_out_channels = [32, 64, n_bins, n_bins]

        if backbone_name.startswith('efficientnet'):
            self.encoder = Encoder(backend)
            self.decoder = DecoderBN(num_classes=128, ind=int(backbone_name[-1]), fusion_mode=fusion_mode)
        elif backbone_name == "unet":
            self.encoder = nn.Identity()
            self.decoder = backend

        self.adaptive_bins_layers = nn.ModuleList()
        self.convs_out = nn.ModuleList()
        # NEU: automatische Kanal-Angleichung vor den Heads
        self.aligns = nn.ModuleList()

        self.convs_out_bg = nn.ModuleList() if self.head_tail_cut else None
        self.convs_htc = nn.ModuleList() if self.head_tail_cut else None
        vit = mViTHTC if self.earlier else mViT

        for (fc, nqc, coc) in zip(feature_channels, n_query_channels, conv_out_channels):
            self.adaptive_bins_layers.append(
                vit(fc, n_query_channels=nqc, patch_size=self.patch_size, dim_out=coc, embedding_dim=128, norm='softmax')
            )

            # 1x1-LazyConv passt In-Channels dynamisch auf nqc an
            self.aligns.append(nn.LazyConv2d(nqc, kernel_size=1, stride=1, padding=0))

            conv_out = nn.Sequential(
                nn.Conv2d(nqc, coc, 1, 1, 0),
                nn.Softmax(dim=1)
            )
            self.convs_out.append(conv_out)

            if self.head_tail_cut:
                conv_htc = nn.Sequential(
                    nn.Conv2d(nqc, 1, 1, 1, 0),
                    nn.Sigmoid()
                )
                self.convs_htc.append(conv_htc)
                if self.earlier:
                    conv_out_bg = nn.Sequential(
                        nn.Conv2d(nqc, coc, 1, 1, 0),
                        nn.Softmax(dim=1)
                    )
                else:
                    conv_out_bg = nn.Sequential(
                        nn.Conv2d(nqc, nqc * 2, 3, 1, 1),
                        nn.BatchNorm2d(nqc * 2),
                        nn.LeakyReLU(),
                        nn.Conv2d(nqc * 2, nqc, 1, 1, 0),
                        nn.BatchNorm2d(nqc),
                        nn.LeakyReLU(),
                        nn.Conv2d(nqc, 1, 1, 1, 0)
                    )
                self.convs_out_bg.append(conv_out_bg)

    def forward(self, x):
        """
        x: DecoderBN liefert je nach fusion_mode z.B. [x_d2, x_d3, out]
        """
        x = self.decoder(self.encoder(x))
        bin_edges_list, pred_list, out_list, centers_list = [], [], [], []
        if self.head_tail_cut:
            htc_prob_list = []

        for i, xx in enumerate(x):
            if self.head_tail_cut & self.earlier:
                bin_widths_normed, range_attention_maps, range_attention_maps_bg = self.adaptive_bins_layers[i](xx)
            else:
                bin_widths_normed, range_attention_maps = self.adaptive_bins_layers[i](xx)

            # Kanal-Align vor den Heads
            aligned = self.aligns[i](range_attention_maps)
            out = self.convs_out[i](aligned)

            if self.head_tail_cut:
                out_htc = self.convs_htc[i](aligned)
                htc_prob_list.append(out_htc)
                if self.earlier:
                    out_bg = self.convs_out_bg[i](range_attention_maps_bg)
                else:
                    pred_bg = self.convs_out_bg[i](aligned)

            bin_widths = (self.max_val - self.min_val) * bin_widths_normed
            bin_widths = F.pad(bin_widths, (1, 0), mode='constant', value=self.min_val)
            bin_edges = torch.cumsum(bin_widths, dim=1)
            centers = 0.5 * (bin_edges[:, :-1] + bin_edges[:, 1:])

            if self.head_tail_cut:
                fg_mask = (out_htc < 0.5).to(torch.float)

            if self.head_tail_cut & self.earlier:
                out = fg_mask * out + (1 - fg_mask) * out_bg

            pred = torch.sum(out * centers[:, :, None, None], dim=1, keepdim=True)

            if self.head_tail_cut & (not self.earlier):
                pred = torch.where(fg_mask > 0, torch.clamp(pred, min=1), torch.clamp(pred_bg, max=1))

            bin_edges_list.append(bin_edges)
            pred_list.append(pred)
            out_list.append(out)
            centers_list.append(centers)

        if self.head_tail_cut:
            return bin_edges_list, pred_list, out_list, centers_list, htc_prob_list
        else:
            return bin_edges_list, pred_list, out_list, centers_list


# =============================================================================
# Chamfer-Loss für Bins
# =============================================================================
class BinsChamferLoss(nn.Module):
    """Bin centers regularizer (AdaBins)."""
    def __init__(self, min_val=1e-8):
        super().__init__()
        self.name = "ChamferLoss"
        self.min_val = min_val

    def forward(self, bins, target_depth_maps):
        # Bin-Mitten -> (N, P, 1)
        bin_centers = 0.5 * (bins[:, 1:] + bins[:, :-1]).unsqueeze(-1)

        # Zielpunkte aus gt (nur valide > min_val)
        target_points = target_depth_maps.flatten(1)  # (N, H*W)
        mask = target_points.ge(self.min_val)         # (N, H*W)

        target_lengths = mask.sum(dim=1).to(torch.long)  # (N,)
        T_max = int(target_lengths.max().item()) if target_lengths.numel() > 0 else 1
        if T_max == 0:
            return torch.zeros((), device=target_depth_maps.device, dtype=target_depth_maps.dtype)

        # pad auf T_max und Form (N, T_max, 1)
        y_list = []
        for n in range(target_points.size(0)):
            valid = target_points[n, mask[n]]
            pad = torch.zeros((T_max - valid.numel(),), device=valid.device, dtype=valid.dtype)
            y_list.append(torch.cat([valid, pad], dim=0))
        y_padded = torch.stack(y_list, dim=0).unsqueeze(-1)

        loss = chamfer_distance_safe(
            x=bin_centers,           # (N, P, 1)
            y=y_padded,              # (N, T_max, 1)
            x_lengths=None,          # alle P gültig
            y_lengths=target_lengths # Anzahl gültiger y-Punkte
        )
        return loss


# =============================================================================
# Wrapper (Training/Vis/Metric)
# =============================================================================
class UBins(BaseHeightPredictor):
    def __init__(self, cfgs):
        super(UBins, self).__init__(cfgs)
        self.adanum = False
        self.fusion_mode = cfgs.get("fusion_mode", 'last')

        self.head_tail_cut = cfgs.get("head_tail_cut", False)
        self.earlier = cfgs.get("earlier", False)

        self.loss_p = cfgs.get("prob_loss", False)
        self.loss_p_bg = cfgs.get("prob_loss_bg", False)

        self.num_bins = cfgs.get("num_classes", 256)
        self.patch_size = cfgs.get("patch_size", 4)

        data_dir = cfgs.get("data_dir", "data/gbh/")
        ndsm_stats_file = os.path.join(data_dir, "ndsm_stats.pickle")
        _, _, _, self.h_max, _ = torch.load(ndsm_stats_file)
        self.h_min = 1 if (self.head_tail_cut & (not self.earlier)) else 1e-8

        kwargs = dict(
            n_bins=self.num_bins,
            min_val=self.h_min,
            max_val=self.h_max,
            head_tail_cut=self.head_tail_cut,
            earlier=self.earlier,
            fusion_mode=self.fusion_mode,
            patch_size=self.patch_size
        )

        self.backbone_name = cfgs.get("backbone", "efficientnetb0")
        if self.backbone_name.startswith("efficientnetb0"):
            ind = self.backbone_name[-1]
            basemodel_name = 'tf_efficientnet_b' + ind + '_ap'
            if os.path.exists('rwightman_gen-efficientnet-pytorch_master'):
                basemodel = torch.hub.load('rwightman_gen-efficientnet-pytorch_master', basemodel_name, source='local', pretrained=True)
            else:
                basemodel = torch.hub.load('rwightman/gen-efficientnet-pytorch', basemodel_name, pretrained=True)
            basemodel.global_pool = nn.Identity()
            basemodel.classifier = nn.Identity()
        elif self.backbone_name == "unet":
            basemodel = _UNet(num_classes=128, fusion_mode=self.fusion_mode)
        else:
            raise NotImplementedError(f"Unknown backbone: {self.backbone_name}")

        self.model = MultiLevelUnetAdaptiveBins(backend=basemodel, backbone_name=self.backbone_name, **kwargs)

        # --- Chamfer Guard: nur aktiv, wenn Gewicht > 0
        self.chamfer_w = cfgs.get("chamfer_weight", 0.01)
        self.binloss = BinsChamferLoss(min_val=self.h_min) if self.chamfer_w > 0 else None
        print(f"[UBins] chamfer_weight={self.chamfer_w} -> binloss={'ON' if self.binloss else 'OFF'}")

        if self.loss_p:
            if self.loss_p == "gaussian":
                self.prob_loss = gaussian_loss
            elif self.loss_p == "laplace":
                self.prob_loss = laplace_loss
            elif self.loss_p == "dirac":
                self.prob_loss = dirac_loss
            elif self.loss_p == "uniform":
                self.prob_loss = uniform_loss
            else:
                raise NotImplementedError
        if self.head_tail_cut:
            if self.loss_p_bg == "dirac":
                self.prob_loss_bg = dirac_loss
            elif self.loss_p_bg == "uniform":
                self.prob_loss_bg = uniform_loss
            elif self.loss_p_bg == "bg":
                self.prob_loss_bg = bg_loss
            elif self.loss_p_bg == "laplace":
                self.prob_loss_bg = laplace_loss
            elif self.loss_p_bg == "gaussian":
                self.prob_loss_bg = gaussian_loss
            else:
                raise NotImplementedError

    def forward(self, x, gt):
        assert "ndsm" in gt, "GT must contain nDSMs."
        if not self.head_tail_cut:
            bins, out_raw, prob, centers = self.model(x)
        else:
            bins, out_raw, prob, centers, htc_prob = self.model(x)

        out = [F.interpolate(o, size=gt["ndsm"].shape[2:], mode='bilinear') for o in out_raw]
        pred = {"ndsm": out[-1], "ndsm_intermediate": out, "bin": bins}
        if self.head_tail_cut:
            pred.update({
                "htc_prob": [torch.clamp(p, min=1e-3, max=1 - 1e-3) for p in htc_prob]
            })
        if self.loss_p:
            pred.update({"prob": prob})

        if self.fusion_mode == 'single':
            loss_weights = [1]
        elif self.fusion_mode == 'third':
            loss_weights = [0.125, 0.25, 0.5, 1]
        else:
            loss_weights = [0.25, 0.5, 1]

        losses = self.get_losses(pred, gt, weights=loss_weights)
        if self.training:
            return losses, pred
        else:
            metric_params = self.get_metric_params(pred, gt)
            return losses, pred, metric_params

    def get_losses(self, pred, gt, weights=[0.25, 0.5, 1]):
        mask = gt["ndsm"] > 0
        losses = {}
        for i in range(len(pred["ndsm_intermediate"])):
            # Chamfer nur berechnen, wenn aktiv
            if self.binloss is not None:
                bin_ch = self.binloss(pred["bin"][i], gt["ndsm"])
            else:
                bin_ch = gt["ndsm"].new_zeros(())

            losses.update({
                "mae_" + str(i): (F.l1_loss(pred["ndsm_intermediate"][i], gt["ndsm"], reduction='none') * mask).sum() / mask.sum(),
                "bin_chamfer_" + str(i): bin_ch
            })
            if self.head_tail_cut:
                losses.update({
                    "cross_entropy_" + str(i): F.binary_cross_entropy(
                        pred["htc_prob"][i],
                        (F.interpolate(gt["ndsm"], size=pred["htc_prob"][i].shape[2:], mode='bilinear', align_corners=True) <= 1).to(torch.float)
                    )
                })
            if self.loss_p:
                loss_prob = self.prob_loss(
                    pred["prob"][i], pred["bin"][i],
                    F.interpolate(gt["ndsm"], size=pred["prob"][i].shape[2:], mode='bilinear', align_corners=True),
                    self.adanum, not self.head_tail_cut
                )
                fg_mask = torch.ones_like(loss_prob) if not self.head_tail_cut else (pred["htc_prob"][i] < 0.5).to(torch.float)
                losses.update({
                    "loss_probability_" + str(i): (loss_prob * fg_mask).sum() / fg_mask.sum() if fg_mask.sum() > 0 else 0
                })
                if self.head_tail_cut & self.earlier & bool(self.loss_p_bg):
                    loss_prob_bg = self.prob_loss_bg(
                        pred["prob"][i], pred["bin"][i],
                        F.interpolate(gt["ndsm"], size=pred["prob"][i].shape[2:], mode='bilinear', align_corners=True),
                        self.adanum, not self.head_tail_cut
                    )
                    losses.update({
                        "loss_probability_bg_" + str(i): (loss_prob_bg * (1 - fg_mask)).sum() / (1 - fg_mask).sum() if (1 - fg_mask).sum() > 0 else 0
                    })
            losses.update({
                "loss_total_" + str(i): losses.get("mae_" + str(i), 0)
                + self.chamfer_w * losses.get("bin_chamfer_" + str(i), 0)
                + losses.get("cross_entropy_" + str(i), 0)
                + losses.get("loss_probability_" + str(i), 0)
                + losses.get("loss_probability_bg_" + str(i), 0)
            })

        loss_total = 0
        for i in range(len(pred["ndsm_intermediate"])):
            loss_total += weights[i] * losses.get("loss_total_" + str(i), 0)
        losses.update({"loss_total": loss_total})
        return losses

    def vis(self, image, pred, gt, validation=False, image_idx=None, save=None):
        prefix = 'val/' if validation else 'train/'
        res = self._vis(self, image, pred, gt, validation, image_idx, save)
        if "htc_prob" in pred:
            for i in range(len(pred["ndsm_intermediate"])):
                flag = (F.interpolate(gt["ndsm"], size=pred["htc_prob"][i].shape[2:], mode='bilinear', align_corners=True)) <= 1
                res.update({
                    prefix + "accuracy_" + str(i): ((pred["htc_prob"][i] > 0.5) == flag).sum() / pred["htc_prob"][i].numel()
                })
        return res

    def get_metric_params(self, pred, gt):
        metric_params = self._get_metric_params(self, pred, gt)
        if self.head_tail_cut:
            flag = (F.interpolate(gt["ndsm"], size=pred["htc_prob"][-1].shape[2:], mode='bilinear', align_corners=True)) <= 1
            metric_params.update({
                "htc_tp": ((pred["htc_prob"][-1] > 0.5) == flag).sum(),
                "htc_sum": pred["htc_prob"][-1].numel()
            })
        return metric_params

    def evaluate(self, eval_dict):
        eval_res = self._evaluate(self, eval_dict)
        if self.head_tail_cut:
            eval_res.update({
                "htc_accuracy": eval_dict["htc_tp"] / eval_dict["htc_sum"]
            })
        return eval_res


