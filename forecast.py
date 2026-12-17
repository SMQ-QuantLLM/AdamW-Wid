"""Optional long-horizon inference candidate, separate from measured training."""

from fractions import Fraction

import torch

from .optimizer import wid_powers


def tail_gain(rate, steps, interval):
    """Sum a decaying sequence of future displacements with bounded storage."""
    if not 0 < rate < 1 or not steps:
        return 0.0
    whole, remainder = divmod(steps, interval)
    # Read four powers once. Double the block size by squaring a scalar.
    block = wid_powers((rate, Fraction(0), Fraction(0)), 4)[0]
    blocks, extra = divmod(whole, 4)
    power, factor = block[extra], block[4]
    while blocks:
        if blocks & 1:
            power *= factor
        factor *= factor
        blocks >>= 1
        if not factor and blocks:
            power = 0.0
            break
    r = float(rate)
    return r * (1 - power) / (1 - r) + (remainder / interval) * r * power


class EpochForecast:
    """Use two consecutive stretches of measured training, keeping two snapshots."""

    def __init__(self, calls):
        if calls < 2:
            raise ValueError("Forecasting needs at least two measured optimizer updates")
        self.points = (calls % 2, calls % 2 + calls // 2)
        self.history = []

    def observe(self, model, calls, step):
        if calls in self.points:
            self.history.append(
                (step, [p.detach().to("cpu", copy=True) for p in model.parameters()])
            )

    @torch.no_grad()
    def project(self, model, step, target):
        """Modify only after the resumable state is saved. Return projection diagnostics."""
        (t0, first), (t1, middle) = self.history
        if not t0 < t1 < step < target:
            raise ValueError("Forecast target must be beyond the measured updates")
        predicted = {}
        for (name, p), a, b in zip(model.named_parameters(), first, middle):
            x = (b - a).flatten().double()
            y = (p.cpu() - b).flatten().double()
            denom = float(x @ x)
            slope = float(x @ y) / denom * (t1 - t0) / (step - t1) if denom else 0.0
            # Without evidence of decay in the same direction, hold the tensor fixed.
            rate = Fraction(round(1024 * slope), 1024) if 0 < slope < 1 else Fraction(0)
            gain = tail_gain(rate, target - step, step - t1)
            if gain:
                p.add_(y.reshape(p.shape).to(p), alpha=gain)
            predicted[name] = {"rate": float(rate), "gain": gain}
        return {"target_logical": target, "observations": [t0, t1, step], "tensors": predicted}
