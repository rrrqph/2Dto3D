"""Arsitektur model: U-Net dengan encoder ResNet34 pretrained ImageNet."""
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp


def build_model(cfg: dict, pretrained: bool = True) -> torch.nn.Module:
    m = cfg["model"]
    return smp.Unet(
        encoder_name=m["encoder"],
        encoder_weights=m["encoder_weights"] if pretrained else None,
        in_channels=3,
        classes=len(cfg["classes"]),
    )


class SegLoss(torch.nn.Module):
    """Cross-entropy berbobot (kelas tipis seperti dinding/jendela) + Dice loss."""

    def __init__(self, class_weights: torch.Tensor):
        super().__init__()
        self.register_buffer("w", class_weights)
        self.dice = smp.losses.DiceLoss(mode="multiclass")

    def forward(self, logits, target):
        return F.cross_entropy(logits, target, weight=self.w) + self.dice(logits, target)


def load_trained(cfg: dict, path, device) -> tuple:
    """Muat checkpoint hasil training. Return (model, checkpoint_dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval(), ckpt
