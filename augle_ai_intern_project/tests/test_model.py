"""Model / loss / schedule tests (require torch)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import encode_targets  # noqa: E402
from train import (DetectionLoss, EarlyStopping, TinyCenterNet,  # noqa: E402
                   build_scheduler, decode_predictions, giou_loss)

SIZE, CLASSES = 128, 3


def _batch(batch_size=2):
    item = encode_targets(np.array([[20, 20, 60, 70]], np.float32),
                          np.array([1]), CLASSES, SIZE, 4, 8)
    batch = {k: torch.stack([torch.from_numpy(item[k])] * batch_size)
             for k in item}
    batch["image"] = torch.randn(batch_size, 3, SIZE, SIZE)
    return batch


def test_forward_shapes():
    model = TinyCenterNet(CLASSES).eval()
    heat, reg = model(torch.randn(2, 3, SIZE, SIZE))
    assert heat.shape == (2, CLASSES, SIZE // 4, SIZE // 4)
    assert reg.shape == (2, 4, SIZE // 4, SIZE // 4)


def test_loss_is_finite_and_all_parameters_receive_gradients():
    torch.manual_seed(0)
    model, crit, batch = TinyCenterNet(CLASSES), DetectionLoss(4), _batch()
    heat, reg = model(batch["image"])
    losses = crit(heat, reg, batch)
    assert all(torch.isfinite(v) for v in losses.values())
    losses["total"].backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, missing
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_giou_loss_known_values():
    box = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    assert giou_loss(box, box).item() < 1e-5
    far = torch.tensor([[1000.0, 1000.0, 1010.0, 1010.0]])
    assert 1.9 < giou_loss(box, far).item() <= 2.0


def test_model_can_overfit_one_batch():
    torch.manual_seed(0)
    model, crit, batch = TinyCenterNet(CLASSES), DetectionLoss(4), _batch()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(60):
        opt.zero_grad(set_to_none=True)
        heat, reg = model(batch["image"])
        loss = crit(heat, reg, batch)["total"]
        first = first if first is not None else loss.item()
        loss.backward()
        opt.step()
    assert loss.item() < 0.7 * first


def test_decode_returns_boxes_in_canvas_pixels():
    heat = torch.full((1, CLASSES, 32, 32), -10.0)
    heat[0, 2, 10, 12] = 10.0
    reg = torch.zeros(1, 4, 32, 32)
    out = decode_predictions(heat, reg, 4, score_thr=0.5)[0]
    assert out["labels"].tolist() == [2]
    cx = (out["boxes"][0, 0] + out["boxes"][0, 2]) / 2
    assert abs(cx - (12 + 0.5) * 4) < 1e-3  # sigmoid(0) = 0.5 offset


def test_scheduler_warmup_then_cosine_decay():
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = build_scheduler(opt, total_steps=100, warmup_steps=10)
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] < lrs[9] <= 1.0 and lrs[-1] < 0.05 and lrs[50] < lrs[10]


def test_early_stopping_modes():
    stop = EarlyStopping(patience=2, mode="min")
    for epoch, value in enumerate([1.0, 0.9, 0.95, 0.96], 1):
        stop.step(value, epoch)
    assert stop.should_stop and stop.best_epoch == 2
