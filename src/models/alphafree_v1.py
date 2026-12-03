"""AlphaFree_v1: AlphaFree + a zero-shot LR channel with a learned weight.

The origin view's InfoNCE logits get one extra term,

    logit_ui = cos(MLP(z_u), MLP(z_i)) / tau_r + lr_lambda * cos(W z_u, W z_i)

    W z      ZCA-whitened item LR (fixed). ZCA whitening removes the anisotropy of LM embeddings, whose raw cosines
             mostly follow one common direction instead of the content (same channel as AlphaFreePost's lambda_text).
    lr_lambda  one learned scalar, init 0, the only parameter on top of AlphaFree's.

Inference ranks by tau_r * logit = cos(MLP(z_u), MLP(z_i)) + tau_r * lr_lambda * cos(W z_u, W z_i). The augmented view
and the alignment loss are AlphaFree's.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.alphafree import AlphaFree
from utils.utils import gather_csr_rows


class AlphaFree_v1(AlphaFree):
    def __init__(self, config, dataloader):
        super(AlphaFree_v1, self).__init__(config, dataloader)
        if self.rec_loss != "infonce" or not config["neg_sample_num"]:
            raise ValueError("AlphaFree_v1 needs rec_loss: infonce and sampled negatives")
        item_lr_white = zca_whiten(self.item_lr)
        self.register_buffer("item_lr_white", item_lr_white, persistent=False)
        self.register_buffer("item_text", F.normalize(item_lr_white, dim=-1), persistent=False)
        # R_ui lookup (sorted user * n_items + item keys) to drop the training target from its user's pooled LR
        indptr, indices, values = self.inter_norm
        rows = torch.repeat_interleave(torch.arange(self.n_users, device=self.device), indptr[1:] - indptr[:-1])
        keys, order = torch.sort(rows * self.n_items + indices)
        self.register_buffer("inter_keys", keys, persistent=False)
        self.register_buffer("inter_vals", values[order], persistent=False)
        self.lr_lambda = nn.Parameter(torch.zeros(()))

    def pool_user_text(self, users, drop_items=None):
        """Normalised sum_h R_uh W z_h, minus R_ui W z_i for the training targets drop_items: with the target in its
        own pooled LR, its self-similarity would inflate cos(W z_u, W z_i)."""
        item_idx, weights, offsets = gather_csr_rows(*self.inter_norm, users)
        user_text = F.embedding_bag(item_idx, self.item_lr_white, offsets, mode="sum", per_sample_weights=weights)
        if drop_items is not None:
            keys = users * self.n_items + drop_items
            pos = torch.searchsorted(self.inter_keys, keys).clamp_max(self.inter_keys.numel() - 1)
            r_ui = torch.where(
                self.inter_keys[pos] == keys, self.inter_vals[pos], torch.zeros_like(self.inter_vals[pos])
            )
            user_text = user_text - r_ui.unsqueeze(1) * self.item_lr_white[drop_items]
        return F.normalize(user_text, dim=-1)

    def calculate_loss(self, interaction):
        users, pos_items, neg_items = interaction[0], interaction[1], interaction[2]
        if neg_items.dim() == 1:
            neg_items = neg_items.unsqueeze(1)

        user_origin, item_origin = self.compute_origin(users)
        user_aug, item_aug = self.compute_aug(users)
        with torch.no_grad():
            cands = torch.cat([pos_items.unsqueeze(1), neg_items], dim=1)
            text = (self.pool_user_text(users, pos_items) @ self.item_text.T).gather(1, cands)
        rec_loss_origin = self.infonce(user_origin, item_origin, pos_items, neg_items, bias=self.lr_lambda * text)
        rec_loss_aug = self.infonce(user_aug, item_aug, pos_items, neg_items)
        align_loss = self.align(user_origin, user_aug) + self.align(item_origin[pos_items], item_aug[pos_items])
        return rec_loss_origin + rec_loss_aug + self.lambda_align * align_loss

    def full_sort_predict(self, interaction):
        if self.eval_item_emb is None:
            self.logger.info(f"lr_lambda={self.lr_lambda.item():.4f}")
        scores = super(AlphaFree_v1, self).full_sort_predict(interaction)
        return scores + self.tau * self.lr_lambda * (self.pool_user_text(interaction[0]) @ self.item_text.T)


def zca_whiten(item_lr, eps=1e-4):
    """ZCA whitening of the rows of ``item_lr``; eps is relative to the largest eigenvalue."""
    centered = item_lr.double() - item_lr.double().mean(0, keepdim=True)
    eigval, eigvec = torch.linalg.eigh(centered.T @ centered / centered.shape[0])
    whitener = eigvec @ torch.diag(1.0 / torch.sqrt(eigval + eps * eigval.max())) @ eigvec.T
    return (centered @ whitener).float()
