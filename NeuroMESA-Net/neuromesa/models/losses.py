
from __future__ import annotations

import torch
import torch.nn.functional as F


def cox_partial_likelihood(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor,
                           mask: torch.Tensor) -> torch.Tensor | None:
 
    keep = mask > 0.5
    if keep.sum() < 2 or event[keep].sum() < 1:
        return None
    r, t, e = risk[keep], time[keep], event[keep]
    order = torch.argsort(t, descending=True)
    r, t, e = r[order], t[order], e[order]
    log_cum = torch.logcumsumexp(r, dim=0)
    # with ties, the risk set of i includes everyone with t_j >= t_i -> take the last index of each tie group
    _, inverse, counts = torch.unique_consecutive(t, return_inverse=True, return_counts=True)
    last = torch.cumsum(counts, 0) - 1
    log_risk_set = log_cum[last[inverse]]
    return -((r - log_risk_set) * e).sum() / e.sum()


def multitask_loss(out: dict, batch: dict, lambda_diag=1.0, lambda_prog=0.5, lambda_reg=1e-4,
                   model=None) -> dict:
    labels = batch["label"]
    valid = labels >= 0
    l_diag = F.cross_entropy(out["logits"][valid], labels[valid]) if valid.any() else out["logits"].sum() * 0
    l_prog = out["risk"].sum() * 0.0
    n_ep = 0
    for k in range(out["risk"].shape[1]):
        lk = cox_partial_likelihood(out["risk"][:, k], batch["time"][:, k], batch["event"][:, k], batch["at_risk"][:, k])
        if lk is not None:
            l_prog = l_prog + lk
            n_ep += 1
    l_prog = l_prog / max(n_ep, 1)
    l_reg = model.l2_penalty() if (model is not None and lambda_reg > 0 and hasattr(model, "l2_penalty")) else l_diag * 0
    total = lambda_diag * l_diag + lambda_prog * l_prog + lambda_reg * l_reg
    return {"total": total, "diag": l_diag.detach(), "prog": l_prog.detach(), "reg": l_reg.detach()}
