"""Gradient Reversal Layer (GRL) + Camera-adversarial head.

GRL paper: Ganin & Lempitsky, "Unsupervised Domain Adaptation by
Backpropagation", ICML 2015.

Usage in this codebase:
  cam_head = CameraClassifier(in_dim=1024, num_cameras=N, lambda_=0.05)
  cam_logits = cam_head(cls_feat)   # shape [B, N]
  cam_loss   = F.cross_entropy(cam_logits, camid)

  In the forward pass the GRL is a passthrough.
  In the backward pass it negates and scales the gradients by lambda_,
  so the backbone is pushed to produce camera-INVARIANT features while
  the camera classifier is simultaneously pushed to predict camera correctly.
"""

import torch
import torch.nn as nn
from torch.autograd import Function


# ─── Core reversal op ────────────────────────────────────────────────────────

class _GRLFunction(Function):
    """Autograd function that negates gradients and scales by lambda_."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float) -> torch.Tensor:
        ctx.lambda_ = float(lambda_)
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        # Negate and scale; return None for lambda_ (not a tensor input)
        return -ctx.lambda_ * grad_output, None


class GradientReversalLayer(nn.Module):
    """Passthrough in forward; reverses & scales gradients in backward.

    Args:
        lambda_: scale factor applied to reversed gradients (default 1.0).
                 Set low (0.05–0.1) when fine-tuning a pre-trained model to
                 avoid destroying discriminative features.
    """

    def __init__(self, lambda_: float = 1.0):
        super().__init__()
        self.lambda_ = lambda_

    def set_lambda(self, lambda_: float) -> None:
        self.lambda_ = float(lambda_)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GRLFunction.apply(x, self.lambda_)

    def extra_repr(self) -> str:
        return f"lambda_={self.lambda_:.4f}"


# ─── Camera adversarial head ─────────────────────────────────────────────────

class CameraClassifier(nn.Module):
    """Two-layer MLP camera-adversarial head placed after a GRL.

    Architecture:
      GRL → Linear(in_dim→256) → ReLU → Dropout(0.3) → Linear(256→num_cameras)

    Args:
        in_dim:       Feature dimension from the backbone (1024 for ViT-Large).
        num_cameras:  Number of camera classes in the training set.
        lambda_:      Initial GRL reversal scale (can be updated via set_lambda).
    """

    def __init__(self, in_dim: int, num_cameras: int, lambda_: float = 0.05):
        super().__init__()
        self.grl = GradientReversalLayer(lambda_)
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_cameras),
        )
        # Xavier-like init (small std) for stable early training
        nn.init.normal_(self.net[0].weight, std=0.01)
        nn.init.constant_(self.net[0].bias, 0.0)
        nn.init.normal_(self.net[3].weight, std=0.01)
        nn.init.constant_(self.net[3].bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.grl(x))

    def set_lambda(self, lambda_: float) -> None:
        self.grl.set_lambda(lambda_)

    def extra_repr(self) -> str:
        return f"lambda_={self.grl.lambda_:.4f}"


# ─── Helper: build camera-ID look-up table ───────────────────────────────────

def build_cam_lut(train_loader):
    """Scan the training loader and build a LUT that remaps raw camera IDs
    (which may be sparse / 1-indexed) to contiguous indices 0..N-1, as
    required by F.cross_entropy.

    Returns:
        num_cameras (int)            – number of unique camera IDs found.
        cam_lut (LongTensor on CUDA) – LUT indexed by raw camera ID.
    """
    raw_ids: set = set()
    for info in train_loader:
        for cid in info['camid'].tolist():
            raw_ids.add(int(cid))

    sorted_ids = sorted(raw_ids)
    max_id = max(sorted_ids)
    lut = torch.zeros(max_id + 1, dtype=torch.long)
    for new_idx, old_id in enumerate(sorted_ids):
        lut[old_id] = new_idx

    return len(sorted_ids), lut.cuda()
