"""Dual-exit loss with false-negative penalty (functional, no custom nn.Module)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from training.ee_hparams import DEFAULT_EE_LOSS_ALPHA, DEFAULT_SALIENCY_BETA


def saliency_weak_localization_loss(
    heatmap: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """
    Differentiable proxy for "fire regions should activate saliency".

    Hard argmax cropping in the forward path does not backpropagate to
    ``saliency_head``; this term provides direct supervision via global average
    activation (weak localization, but stable gradients).
    """
    # [B,1,H,W] -> [B]
    m = heatmap.mean(dim=(2, 3)).squeeze(1).clamp(1e-6, 1.0 - 1e-6)
    # BCE on probabilities is not autocast-safe; run this term in fp32.
    with torch.amp.autocast(device_type=m.device.type, enabled=False):
        return F.binary_cross_entropy(m.float(), targets.float())


def early_exit_loss(
    logits_ee: torch.Tensor,
    logits_final: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = DEFAULT_EE_LOSS_ALPHA,
    fn_penalty: float = 20.0,
    *,
    heatmap: torch.Tensor | None = None,
    saliency_beta: float = DEFAULT_SALIENCY_BETA,
    ee_class_weights: torch.Tensor | None = None,
    separation_weight: float = 0.0,
    separation_margin: float = 0.4,
) -> torch.Tensor:
    """Weighted CE on both exits; extra weight when fire is missed at exit 1."""
    loss_ee = F.cross_entropy(
        logits_ee,
        targets,
        reduction="none",
        weight=ee_class_weights,
    )
    loss_final = F.cross_entropy(logits_final, targets, reduction="none")

    preds_ee = torch.argmax(logits_ee, dim=1)
    penalty_mask = (targets == 1) & (preds_ee == 0)
    loss_ee = loss_ee.clone()
    loss_ee[penalty_mask] *= fn_penalty

    total = alpha * loss_ee.mean() + (1.0 - alpha) * loss_final.mean()
    if separation_weight > 0.0:
        margin = logits_ee[:, 1] - logits_ee[:, 0]
        fire_mask = targets == 1
        clear_mask = targets == 0
        sep_terms = []
        if int(fire_mask.sum()) > 0:
            sep_terms.append(F.relu(float(separation_margin) - margin[fire_mask]).mean())
        if int(clear_mask.sum()) > 0:
            sep_terms.append(F.relu(margin[clear_mask] + float(separation_margin)).mean())
        if sep_terms:
            total = total + float(separation_weight) * torch.stack(sep_terms).mean()
    if heatmap is not None and saliency_beta > 0.0:
        total = total + saliency_beta * saliency_weak_localization_loss(
            heatmap, targets
        )
    return total


def _main() -> None:
    logits_ee = torch.tensor([[2.0, 0.5], [0.1, 3.0]])
    logits_f = torch.tensor([[1.5, 1.0], [0.2, 2.5]])
    targets = torch.tensor([0, 1])
    loss = early_exit_loss(logits_ee, logits_f, targets)
    print("sample early_exit_loss:", float(loss))


if __name__ == "__main__":
    _main()
