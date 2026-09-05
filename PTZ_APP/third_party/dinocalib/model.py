"""
DINOv3AdvancedDecoder and factory function for the advanced court-KP model.

Self-contained: imports DINOv3 from <repo_root>/dinov3, court geometry from
dataset.py in the same directory.
"""

import math
import os
import sys
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

# ── DINOv3 backbone loading ────────────────────────────────────────────────────
_DINOV3_PATH = os.path.join(_DIR, "..", "dinov3")
if _DINOV3_PATH not in sys.path:
    sys.path.insert(0, _DINOV3_PATH)

try:
    from dinov3.hub.backbones import (
        dinov3_vitb16, dinov3_vits16, dinov3_vitl16, dinov3_vits16plus,
    )
except ImportError:
    try:
        from hub.backbones import (
            dinov3_vitb16, dinov3_vits16, dinov3_vitl16, dinov3_vits16plus,
        )
    except ImportError:
        dinov3_vitb16 = dinov3_vits16 = dinov3_vitl16 = dinov3_vits16plus = None


# ── primitive assignment buffer ────────────────────────────────────────────────

def _build_primitive_assignment() -> torch.Tensor:
    """Maps each getFIBACourtPoints() channel to its FIBA primitive class (0-17)."""
    try:
        from dataset import getFIBACourtPoints, getFIBACourtPrimitives
    except ImportError:
        return torch.full((139,), -1, dtype=torch.long)

    pts = getFIBACourtPoints()
    primitives = getFIBACourtPrimitives()
    N = len(pts)
    assignment = torch.full((N + 1,), -1, dtype=torch.long)

    def _dist_line(px, py, x1, y1, x2, y2):
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        if L2 < 1e-10:
            return math.hypot(px - x1, py - y1)
        t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / L2))
        return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    def _dist_arc(px, py, cx, cy, r):
        return abs(math.hypot(px - cx, py - cy) - r)

    for j in range(N):
        px, py = float(pts[j, 0]), float(pts[j, 1])
        best_cls, best_d = -1, float("inf")
        for prim in primitives:
            if prim["type"] == "line":
                x1, y1 = prim["p1"]
                x2, y2 = prim["p2"]
                d = _dist_line(px, py, x1, y1, x2, y2)
            else:
                d = _dist_arc(px, py, prim["cx"], prim["cy"], prim["r"])
            if d < best_d:
                best_d, best_cls = d, int(prim["cls"])
        assignment[j] = best_cls

    return assignment


# ── DINOv3AdvancedDecoder ──────────────────────────────────────────────────────

class DINOv3AdvancedDecoder(nn.Module):
    """
    Advanced FIBA court keypoint detector built on DINOv3.

    Architecture: DINOv3 backbone → pixel-shuffle upsampler (H/16→H/4) →
    3-layer Conv decoder → channel-softmax → DSNT coords.
    Optional: per-keypoint aleatoric uncertainty head.

    Output dict keys:
      kp_heatmaps : (B, C, H/4, W/4)  raw logits
      kp_probs    : (B, C, H/4, W/4)  softmax probs
      kp_coords   : (B, C, 2)          DSNT [-1,1]
      prim_sim    : (B, C)             intra-primitive feature similarity
      prim_valid  : (C,) bool

    With return_intermediates=True:
      feat_backbone, feat_shared, feat_kp_decoder_input
    """

    def __init__(
        self,
        dinov3_model: str = "vitb16",
        pretrained: bool = True,
        repo_dir: str = None,
        weights_url: str = None,
        source: str = "github",
        court_heatmap_channels: Optional[int] = None,
        use_kp_shared: bool = True,
        use_uncertainty: bool = True,
        prim_assignment: Optional[torch.Tensor] = None,
    ):
        super().__init__()

        if "vits" in dinov3_model.lower():
            embed_dim = 384
        elif "vitb" in dinov3_model.lower():
            embed_dim = 768
        elif "vitl" in dinov3_model.lower():
            embed_dim = 1024
        elif "vith" in dinov3_model.lower():
            embed_dim = 1280
        else:
            embed_dim = 768

        if repo_dir is not None and source == "local":
            rp = os.path.abspath(repo_dir)
            # _DIR (DINOCalib/) is already on sys.path, so Python may have cached
            # the repo root folder as the 'dinov3' package instead of the inner
            # dinov3/ package inside it.  Clear the stale cache, then push rp to
            # the front so the correct inner package takes precedence.
            for _k in [k for k in sys.modules if k == "dinov3" or k.startswith("dinov3.")]:
                del sys.modules[_k]
            if rp not in sys.path:
                sys.path.insert(0, rp)
            import importlib as _il
            try:
                _bb = _il.import_module("dinov3.hub.backbones")
            except ModuleNotFoundError as _e:
                raise ImportError(
                    f"Cannot import 'dinov3.hub.backbones' from {rp!r}. "
                    f"Expected layout: {rp}/dinov3/hub/backbones.py"
                ) from _e
            fn_name = (dinov3_model if dinov3_model.startswith("dinov3_")
                       else f"dinov3_{dinov3_model}")
            hub_fn = getattr(_bb, fn_name, None)
            if hub_fn is None:
                raise ValueError(f"'{fn_name}' not found in dinov3.hub.backbones")
            self.backbone = hub_fn(pretrained=pretrained)
            if hasattr(self.backbone, "embed_dim") and self.backbone.embed_dim != embed_dim:
                embed_dim = self.backbone.embed_dim
        else:
            name = dinov3_model.replace("dinov3_", "").lower()
            _map = {
                "vits16":     dinov3_vits16,
                "vits16plus": dinov3_vits16plus,
                "vitb16":     dinov3_vitb16,
                "vitl16":     dinov3_vitl16,
            }
            loader = _map.get(name)
            if loader is None:
                raise ValueError(f"Unknown DINOv3 model: {dinov3_model}")
            self.backbone = loader(pretrained=pretrained)

        self.embed_dim      = embed_dim
        self.patch_size     = 16
        self.use_kp_shared  = bool(use_kp_shared)
        self.use_uncertainty = bool(use_uncertainty)

        if court_heatmap_channels is None:
            from dataset import default_fiba_court_kp_heatmap_channels
            self.court_heatmap_channels = default_fiba_court_kp_heatmap_channels()
        else:
            self.court_heatmap_channels = int(court_heatmap_channels)

        # ── 1. H/16 → H/4 upsampler ──────────────────────────────────────
        if use_kp_shared:
            self.kp_shared = nn.Sequential(
                nn.Conv2d(embed_dim, 256 * 4, kernel_size=3, padding=1, bias=False),
                nn.PixelShuffle(2),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256 * 4, kernel_size=3, padding=1, bias=False),
                nn.PixelShuffle(2),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
            )

        # ── 2. KP decoder ─────────────────────────────────────────────────
        if use_kp_shared:
            kp_dec_in = 256
            self.kp_decoder = nn.Sequential(
                nn.Conv2d(kp_dec_in, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, self.court_heatmap_channels, kernel_size=1),
            )
        else:
            self.kp_decoder = nn.Sequential(
                nn.ConvTranspose2d(self.embed_dim, 256, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(256, 256, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(256, 256, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, self.court_heatmap_channels, kernel_size=1),
            )

        # ── 3. aleatoric uncertainty head ─────────────────────────────────
        if use_uncertainty:
            self.register_buffer(
                "_prim_assignment",
                prim_assignment if prim_assignment is not None else _build_primitive_assignment(),
                persistent=False,
            )

    def forward(self, x: Tensor, return_intermediates: bool = False) -> dict:
        B = x.shape[0]

        result  = self.backbone.get_intermediate_layers(
            x, n=1, reshape=True, return_class_token=False)
        x_fused = list(result)[-1]

        if self.use_kp_shared:
            shared_feat = self.kp_shared(x_fused)
        else:
            shared_feat = x_fused

        fused_kp  = shared_feat
        kp_logits = self.kp_decoder(fused_kp)

        kp_probs = torch.softmax(
            kp_logits.permute(0, 2, 3, 1), dim=-1
        ).permute(0, 3, 1, 2).clamp(1e-4, 1.0 - 1e-4)

        out: dict = {
            "kp_heatmaps": kp_logits,
            "kp_probs":    kp_probs,
        }

        if self.use_uncertainty:
            C = kp_probs.shape[1]
            feat = fused_kp
            probs_d = kp_probs.detach()
            probs_n = probs_d / (probs_d.sum(dim=(-2, -1), keepdim=True) + 1e-6)
            if feat.shape[-2:] != probs_n.shape[-2:]:
                feat = F.interpolate(feat, size=probs_n.shape[-2:],
                                     mode="bilinear", align_corners=False)
            kp_feat = torch.einsum("bdhw,bchw->bcd", feat, probs_n)

            prim_assign = self._prim_assignment[:C]
            valid       = prim_assign >= 0
            feat_n      = F.normalize(kp_feat, dim=-1)
            n_prim      = int(prim_assign[valid].max().item()) + 1 if valid.any() else 1
            one_hot     = torch.zeros(C, n_prim, device=kp_feat.device)
            if valid.any():
                one_hot[valid, prim_assign[valid]] = 1.0

            vis_conf = probs_d.amax(dim=(-2, -1))                              # (B, C)  — 0=invisible, 1=confident
            grp_sum  = torch.einsum("bcd,bc,cp->bpd", feat_n, vis_conf, one_hot)
            grp_cnt  = torch.einsum("bc,cp->bp",      vis_conf, one_hot)
            grp_mean = F.normalize(grp_sum / grp_cnt.unsqueeze(-1).clamp(min=1e-6), dim=-1)
            grp_per_kp = grp_mean[:, prim_assign.clamp(min=0), :]
            prim_sim   = (feat_n * grp_per_kp).sum(dim=-1)
            prim_sim   = torch.where(
                valid.unsqueeze(0).expand(B, -1),
                prim_sim,
                torch.full_like(prim_sim, 0.5),
            )
            out["prim_sim"]    = prim_sim
            out["prim_valid"]  = valid

        if return_intermediates:
            out["feat_backbone"]          = x_fused
            out["feat_shared"]            = shared_feat
            out["feat_kp_decoder_input"]  = fused_kp

        return out


def makeAdvancedModel(
    dinov3_model: str = "vitb16",
    pretrained: bool = True,
    repo_dir: str = None,
    weights_url: str = None,
    source: str = "github",
    court_heatmap_channels: Optional[int] = None,
    use_uncertainty: bool = True,
    use_kp_shared: bool = True,
    prim_assignment: Optional[torch.Tensor] = None,
) -> DINOv3AdvancedDecoder:
    """Factory for DINOv3AdvancedDecoder."""
    return DINOv3AdvancedDecoder(
        dinov3_model=dinov3_model,
        pretrained=pretrained,
        repo_dir=repo_dir,
        weights_url=weights_url,
        source=source,
        court_heatmap_channels=court_heatmap_channels,
        use_uncertainty=use_uncertainty,
        use_kp_shared=use_kp_shared,
        prim_assignment=prim_assignment,
    )
