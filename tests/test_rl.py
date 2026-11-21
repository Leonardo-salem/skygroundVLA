import pytest
import torch

from skyground_vla import rl


def test_group_advantages_normalise_within_the_group():
    adv = rl.group_advantages([1.0, 0.0, 0.0, 0.0])
    assert adv[0] == pytest.approx(3**0.5)
    assert adv[1:] == pytest.approx([-(3**-0.5)] * 3)
    assert sum(adv) == pytest.approx(0.0)


def test_group_advantages_are_zero_when_every_flight_agrees():
    assert rl.group_advantages([1.0] * 8) == [0.0] * 8
    assert rl.group_advantages([0.0] * 4) == [0.0] * 4


def test_clipped_loss_at_ratio_one_is_the_policy_gradient():
    logp = torch.log(torch.tensor([[0.5, 0.8], [0.0, 0.25]]).clamp(min=1e-9))
    mask = torch.tensor([[True, True], [False, True]])
    logp = logp * mask
    logp.requires_grad_(True)
    adv = torch.tensor([1.0, -2.0])
    loss, clipped = rl.clipped_loss(logp, logp.detach(), adv, mask, 0.2, 0.28)
    assert loss.item() == pytest.approx(-(1.0 + 1.0 - 2.0))
    assert clipped.item() == 0.0
    loss.backward()
    # d(-A * ratio) / d logp = -A at ratio 1, only on answer tokens
    assert logp.grad.tolist() == [[-1.0, -1.0], [0.0, 2.0]]


def test_clipped_loss_stops_the_gradient_outside_the_trust_region():
    old = torch.zeros(4, 1)
    # ratios 1.5 (above 1 + 0.28), 0.5 (below 1 - 0.2), each with a positive and a negative advantage
    logp = torch.log(torch.tensor([[1.5], [1.5], [0.5], [0.5]])).requires_grad_(True)
    adv = torch.tensor([1.0, -1.0, 1.0, -1.0])
    mask = torch.ones(4, 1, dtype=torch.bool)
    loss, clipped = rl.clipped_loss(logp, old, adv, mask, 0.2, 0.28)
    loss.backward()
    grad = logp.grad[:, 0].tolist()
    assert grad[0] == 0.0 and grad[3] == 0.0  # clipped: pushing further would leave the region
    assert grad[1] == pytest.approx(1.5) and grad[2] == pytest.approx(-0.5)  # pulled back: not clipped
    assert clipped.item() == 0.5
    assert loss.item() == pytest.approx(-(1.28 - 1.5 + 0.5 - 0.8))
