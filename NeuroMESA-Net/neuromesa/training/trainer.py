
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader

from neuromesa.models.losses import multitask_loss


@dataclass
class TrainHistory:
    train_loss: list = field(default_factory=list)
    val_loss: list = field(default_factory=list)
    train_acc: list = field(default_factory=list)
    val_acc: list = field(default_factory=list)
    best_epoch: int = -1
    stopped_epoch: int = -1
    seconds: float = 0.0

    def as_dict(self):
        return self.__dict__.copy()


def _to_device(batch: dict, device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def run_epoch(model, loader, device, optimizer=None, scaler=None, loss_kw=None, amp=False):
    train = optimizer is not None
    model.train(train)
    tot, n, correct = 0.0, 0, 0
    for batch in loader:
        batch = _to_device(batch, device)
        with torch.set_grad_enabled(train), torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            out = model(batch)
            if "risk" not in out:  # diagnosis-only baselines
                out = {**out, "risk": out["logits"][:, :0]}
            losses = multitask_loss(out, batch, model=model, **(loss_kw or {}))
        if train:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(losses["total"]).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
        bs = batch["label"].shape[0]
        # validation loss for model selection excludes the weight penalty
        tot += (losses["total"].item() - (loss_kw or {}).get("lambda_reg", 0) * losses["reg"].item()) * bs
        n += bs
        valid = batch["label"] >= 0
        correct += (out["logits"].argmax(1)[valid] == batch["label"][valid]).sum().item()
    return tot / max(n, 1), correct / max(n, 1)


def fit(model, train_loader: DataLoader, val_loader: DataLoader, cfg: dict, device, logger=None,
        continue_after_stop: bool | None = None) -> tuple[torch.nn.Module, TrainHistory]:

    tc = cfg["training"]
    if continue_after_stop is None:
        continue_after_stop = bool(tc.get("continue_after_stop", False))
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["learning_rate"], weight_decay=tc.get("weight_decay", 0.01))
    use_amp = bool(tc.get("amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    loss_kw = {"lambda_diag": tc["lambda_diag"], "lambda_prog": tc["lambda_prog"], "lambda_reg": tc["lambda_reg"]}
    hist, best, best_state, wait = TrainHistory(), float("inf"), None, 0
    t0 = time.time()
    for epoch in range(1, tc["max_epochs"] + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, device, opt, scaler, loss_kw, use_amp)
        va_loss, va_acc = run_epoch(model, val_loader, device, None, None, loss_kw, use_amp)
        hist.train_loss.append(tr_loss); hist.val_loss.append(va_loss)
        hist.train_acc.append(tr_acc); hist.val_acc.append(va_acc)
        if va_loss < best - 1e-6:
            best, best_state, wait, hist.best_epoch = va_loss, copy.deepcopy(model.state_dict()), 0, epoch
        else:
            wait += 1
        if logger:
            logger.info(f"epoch {epoch:3d} | train {tr_loss:.4f}/{tr_acc:.4f} | val {va_loss:.4f}/{va_acc:.4f}")
        if wait >= tc["early_stopping_patience"] and hist.stopped_epoch < 0:
            hist.stopped_epoch = epoch
            if not continue_after_stop:
                break
    if hist.stopped_epoch < 0:
        hist.stopped_epoch = epoch
    hist.seconds = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist


@torch.no_grad()
def predict(model, loader: DataLoader, device) -> dict:
    model.eval().to(device)
    ids, probs, risks, labels, embs, avail = [], [], [], [], [], []
    times, events, at_risk = [], [], []
    for batch in loader:
        b = _to_device(batch, device)
        out = model(b)
        ids += batch["subject_id"]
        probs.append(torch.softmax(out["logits"].float(), 1).cpu())
        risks.append(out["risk"].float().cpu() if "risk" in out else torch.zeros(len(batch["subject_id"]), 0))
        embs.append(out["embedding"].float().cpu() if "embedding" in out else torch.zeros(len(batch["subject_id"]), 0))
        labels.append(batch["label"]); avail.append(batch["availability"])
        times.append(batch["time"]); events.append(batch["event"]); at_risk.append(batch["at_risk"])
    cat = lambda xs: torch.cat(xs).numpy()
    return {"subject_id": np.array(ids), "proba": cat(probs), "risk": cat(risks), "embedding": cat(embs),
            "label": cat(labels), "availability": cat(avail), "time": cat(times), "event": cat(events),
            "at_risk": cat(at_risk)}
