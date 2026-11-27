"""AlphaFree with inference-time post-processing: an LR kNN channel and a shift of the unreachable candidates.

Training, parameters and checkpoints are AlphaFree's (official checkpoints load with ``strict=True``); only the
scores change:

    s_ui = s^m_ui + lambda_text * g_i * s^t_ui + shift_out * 1[i not in I+_u]

    s^m   AlphaFree's score, cos(MLP(z_u), MLP(z_i))
    s^t   LR kNN, cos(mean of the history's whitened LRs, whitened z_i). ZCA whitening removes the anisotropy of
          LM embeddings, whose raw cosines mostly follow one common direction instead of the content.
    g_i   text_gate: all = 1, degree = 1 / (1 + ln(1 + deg_i)), tail = 1[deg_i <= 20], pool = 1[i not in I+_u]
    I+_u  AlphaFree's augmented interactions (I_u and the co-occurring neighbours of its items), i.e. the
          collaboratively reachable items. shift_out < 0 hands top-K slots from unreachable candidates to
          reachable ones, whose hit rate per slot is far higher.

With lambda_text = shift_out = 0 the scores are AlphaFree's. When training, validation uses the post-processed
scores too, so early stopping selects for the final scorer.
"""

import torch
import torch.nn.functional as F

from models.alphafree import AlphaFree
from utils.utils import gather_csr_rows

TEXT_GATES = ("all", "degree", "tail", "pool")


class AlphaFreePost(AlphaFree):
    def __init__(self, config, dataloader):
        super(AlphaFreePost, self).__init__(config, dataloader)
        self.lambda_text = config["lambda_text"] or 0.0
        self.text_gate = config["text_gate"] or "all"
        self.shift_out = config["shift_out"] or 0.0
        if self.text_gate not in TEXT_GATES:
            raise ValueError(f"text_gate must be one of {' / '.join(TEXT_GATES)}")

        if self.lambda_text:
            item_lr_white = zca_whiten(self.item_lr)
            self.register_buffer("item_lr_white", item_lr_white, persistent=False)
            self.register_buffer("item_text", F.normalize(item_lr_white, dim=-1), persistent=False)
            item_deg = torch.from_numpy((dataloader.inter_matrix(form="csr") > 0).sum(axis=0).A1).float()
            item_gate = {"degree": 1.0 / (1.0 + torch.log1p(item_deg)), "tail": (item_deg <= 20).float()}
            if self.text_gate in item_gate:
                self.register_buffer("item_gate", item_gate[self.text_gate].to(self.device), persistent=False)

    def _unreachable(self, users):
        """(B, n_items) mask of 1[i not in I+_u]."""
        indptr = self.inter_aug_norm[0]
        lens = indptr[users + 1] - indptr[users]
        items, _, _ = gather_csr_rows(*self.inter_aug_norm, users)
        rows = torch.repeat_interleave(torch.arange(users.numel(), device=users.device), lens)
        mask = torch.ones(users.numel(), self.n_items, dtype=torch.bool, device=users.device)
        mask[rows, items] = False
        return mask

    def _text_scores(self, users):
        items, weights, offsets = gather_csr_rows(*self.inter_norm, users)
        user_text = F.embedding_bag(items, self.item_lr_white, offsets, mode="sum", per_sample_weights=weights)
        return F.normalize(user_text, dim=-1) @ self.item_text.T

    def full_sort_predict(self, interaction):
        users = interaction[0]
        scores = super(AlphaFreePost, self).full_sort_predict(interaction)
        needs_pool = self.shift_out or (self.lambda_text and self.text_gate == "pool")
        unreachable = self._unreachable(users) if needs_pool else None
        if self.lambda_text:
            text_scores = self._text_scores(users)
            if self.text_gate == "pool":
                text_scores = text_scores * unreachable
            elif self.text_gate != "all":
                text_scores = text_scores * self.item_gate
            scores = scores + self.lambda_text * text_scores
        if self.shift_out:
            scores = torch.where(unreachable, scores + self.shift_out, scores)
        return scores


def zca_whiten(item_lr, eps=1e-4):
    """ZCA whitening of the rows of ``item_lr``; eps is relative to the largest eigenvalue."""
    centered = item_lr.double() - item_lr.double().mean(0, keepdim=True)
    eigval, eigvec = torch.linalg.eigh(centered.T @ centered / centered.shape[0])
    whitener = eigvec @ torch.diag(1.0 / torch.sqrt(eigval + eps * eigval.max())) @ eigvec.T
    return (centered @ whitener).float()
