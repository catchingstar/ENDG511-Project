"""Shared early-exit training hyperparameters.

Best point from the saliency α–β ablation (``experiments.run_saliency_alpha_ablation``):
``alpha`` weights Stage-1 vs Stage-2 CE in :func:`training.cost_functions.early_exit_loss`;
``saliency_beta`` scales the global saliency auxiliary term.
"""

DEFAULT_EE_LOSS_ALPHA = 0.4
DEFAULT_SALIENCY_BETA = 0.2
