"""Geometric weight forecasts for export or feedback into the next AdamW update."""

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
        """Apply the forecast in place without replacing the parameter objects."""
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


def record_feedback(meta, report):
    step = meta["progress"]["logical"]
    meta["feedback"] = {
        "count": meta.get("feedback", {}).get("count", 0) + 1,
        "last_step": step,
        "target_logical": report["target_logical"],
    }
    print(f"Applied forecast for step {report['target_logical']:,} at step {step:,}.", flush=True)


class FeedbackCycle(EpochForecast):
    """Take two snapshots per cycle and project one observed interval forward."""

    def __init__(self, every, start):
        super().__init__(every)
        self.every = every
        self.start = start

    def before_update(self, model, meta):
        progress = meta["progress"]
        offset = progress["updates"] - self.start
        step = progress["logical"]
        if offset == self.every:
            # Feed the prediction back only when another real update will follow.
            interval = step - self.history[-1][0]
            report = self.project(model, step, step + interval)
            record_feedback(meta, report)
            self.history.clear()
            self.start = progress["updates"]
            offset = 0
        self.observe(model, offset, step)

    def description(self):
        return {"every": self.every, "start": self.start, "steps": [t for t, _ in self.history]}

    @classmethod
    def restore(cls, model, spec):
        cycle = cls(spec["every"], spec["start"])
        for t in spec["steps"]:
            cycle.history.append((t,[torch.empty_like(p,device="cpu") for p in model.parameters()]))
        return cycle
