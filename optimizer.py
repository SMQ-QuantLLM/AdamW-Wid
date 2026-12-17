"""AdamW with a bounded Wid inverse for blocks of constant forcing."""

import math
import struct
from fractions import Fraction
from functools import lru_cache

import torch

from SMQLLM.wid_jump import _coupled_inverse, mpz

from . import loss as loss_field


@lru_cache(maxsize=64)
def wid_powers(rates, span):
    """Read all three time kernels from the same inverse, once per block size.

    B is wide enough for each coefficient in the product of the three
    geometric series. Cancelling two factors isolates powers of the third.
    The clock identifies the coefficient request, independent of corpus size.
    """
    if span < 1 or len(rates) != 3 or any(not 0 <= r <= 1 for r in rates):
        raise ValueError("Expected three decay factors in [0,1] and a positive span")
    q = math.lcm(*(r.denominator for r in rates))
    p = [int(r * q) for r in rates]
    clock = struct.pack(">ddd", *map(float, rates))
    bits = 8 * len(clock)
    slot = max(bits, (math.comb(span + 2, 2) * q**span).bit_length())
    den = math.prod(1 - (mpz(x) << slot) for x in p)
    _, series = _coupled_inverse(den, slot * (span + 1), int.from_bytes(clock, "big"), bits)
    mask = (mpz(1) << slot) - 1
    h = [int((series >> (slot * i)) & mask) for i in range(span + 1)]
    result = []
    for i in range(3):
        b, c = [x for j, x in enumerate(p) if i != j]
        result.append(
            tuple(
                (h[j] - ((b + c) * h[j - 1] if j else 0) + (b * c * h[j - 2] if j > 1 else 0))
                / q**j
                for j in range(span + 1)
            )
        )
    return tuple(result)


def kernels(group, span):
    a, b = group["betas"]
    d = 1 - Fraction(str(group["lr"])) * Fraction(str(group["weight_decay"]))
    return wid_powers((Fraction(str(a)), Fraction(str(b)), d), span)


class WidAdamW(torch.optim.AdamW):
    """One real gradient for a block. span=1 delegates to PyTorch AdamW.

    For the multi-update prototype use dense float32 or float64 gradients.
    A closure is evaluated at the estimated midpoint and must call backward.
    Each parameter group may specify a gain or per-slice gain along axis zero.
    """

    def __init__(self, params, lr=0.003, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(
            params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, foreach=False
        )
        self.loss_register = 0
        if (
            not all(math.isfinite(x) for x in (lr, *betas, eps, weight_decay))
            or eps <= 0
            or lr * weight_decay >= 1
        ):
            raise ValueError(
                "Expected finite settings, positive epsilon and lr * weight decay below one"
            )

    def _probe(self, closure, span):
        # Preserve original bits even if the closure raises. Subtracting a
        # floating-point lookahead in reverse can change the starting weights.
        saved = []
        try:
            for group in self.param_groups:
                a, b = group["betas"]
                for p in group["params"]:
                    state = self.state.get(p)
                    if not state:
                        continue
                    step = int(state["step"].item())
                    saved.append((p, p.clone()))
                    scale = -(span / 2) * group["lr"] / (1 - a**step)
                    denom = (state["exp_avg_sq"] / (1 - b**step)).sqrt_().add_(group["eps"])
                    p.addcdiv_(state["exp_avg"], denom, value=scale)
            with torch.enable_grad():
                return closure()
        finally:
            for p, original in saved:
                p.copy_(original)

    @torch.no_grad()
    def step(self, closure=None, *, span=1, loss=None):
        """Record one measured scalar per gradient, including multi-batch updates."""
        if not isinstance(span, int) or span < 1:
            raise ValueError("span must be a positive integer")
        if closure is not None and loss is not None:
            raise ValueError("Supply a loss or a closure returning the loss")
        if closure is not None:
            if span == 1:
                with torch.enable_grad():
                    loss = closure()
            else:
                loss = self._probe(closure, span)
        register = self.loss_register
        if loss is not None:
            value = loss.detach().item() if isinstance(loss, torch.Tensor) else loss
            register = loss_field.append(register, value)
        if span == 1:
            super().step()
            # A float32 counter stops advancing by one at 2**24 batches.
            for state in self.state.values():
                if "step" in state and state["step"].dtype != torch.float64:
                    state["step"] = state["step"].double()
            self.loss_register = register
            return loss
        for group in self.param_groups:
            a, b = group["betas"]
            am, av, decay = kernels(group, span)
            gain = group.get("gain", 1.0)
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                if g.is_sparse or p.dtype not in (torch.float32, torch.float64):
                    raise ValueError("WidAdamW requires dense float32 or float64 parameters")
                state = self.state[p]
                if not state:
                    state.update(
                        step=torch.tensor(0.0, dtype=torch.float64),
                        exp_avg=torch.zeros_like(p),
                        exp_avg_sq=torch.zeros_like(p),
                    )
                t = int(state["step"].item())
                m, v = state["exp_avg"], state["exp_avg_sq"]
                # All intermediate moments refer to the same original m,v.
                # Work space is independent of the number of training epochs.
                delta = p * (decay[span] - 1.0)
                for j in range(1, span + 1):
                    first = torch.lerp(m, g, 1 - am[j])
                    second = torch.addcmul(v * av[j], g, g, value=1 - av[j])
                    denom = (second / (1 - b ** (t + j))).sqrt_().add_(group["eps"])
                    scale = -group["lr"] * decay[span - j] / (1 - a ** (t + j))
                    delta.addcdiv_(first, denom, value=scale)
                m.copy_(first)
                v.copy_(second)
                state["step"].add_(span)
                if isinstance(gain, tuple):
                    for part, change, s in zip(p.chunk(len(gain)), delta.chunk(len(gain)), gain):
                        part.add_(change, alpha=s)
                else:
                    p.add_(delta, alpha=gain)
        self.loss_register = register
        return loss


def groups(model):
    """Use the gains selected in the held-out text experiment."""
    grouped = {}
    for name, p in model.named_parameters():
        if name.startswith(("pos.", "token.")):
            gain = 0.8
        elif ".self_attn.in_proj_" in name:
            gain = (0.55, 0.55, 0.73)
        elif name.startswith(("norm.", "output.")):
            gain = 0.91
        else:
            gain = 0.73
        grouped.setdefault(gain, []).append(p)
    return [{"params": params, "gain": gain} for gain, params in grouped.items()]
