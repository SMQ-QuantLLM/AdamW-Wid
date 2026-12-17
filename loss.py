"""Loss field at the least significant end of the Wid checkpoint, above its CRC."""

import math
import struct

# Most recent measurement in the low 64 bits, older measurements above it.
# The high word counts observations, including those displaced from the window.
WINDOW = 128
WORD = struct.Struct(">d")
WORDS = struct.Struct(f">{WINDOW}d")
SIZE = WORDS.size + 8
DATA_BITS = 8 * WORDS.size
MASK = (1 << DATA_BITS) - 1


def append(register, loss):
    value = float(loss)
    if not math.isfinite(value):
        raise FloatingPointError("Nonfinite training loss")
    count = (register >> DATA_BITS) + 1
    newest = int.from_bytes(WORD.pack(value), "big")
    return (count << DATA_BITS) | ((register << 64) & MASK) | newest


def measurements(register):
    """Return only observations that were written, in chronological order."""
    n = min(WINDOW, register >> DATA_BITS)
    if not n:
        return ()
    return WORDS.unpack((register & MASK).to_bytes(WORDS.size, "big"))[-n:]


def summary(register):
    history = measurements(register)
    return {
        "observations": register >> DATA_BITS,
        "latest": history[-1] if history else None,
        "window": len(history),
        "mean": math.fsum(history) / len(history) if history else None,
    }


def guidance(register, updates):
    """Estimate support for a falling trend from recent real gradient evaluations.

    Fit at most eight nonoverlapping block means. The normal CDF of the
    standardized slope is a directional score, not a calibrated probability.
    """
    values = measurements(register)[-updates:]
    n = len(values)
    if n < 4:
        return {"samples": n, "persistence": 1.0, "trend": "insufficient history"}
    width = max(1, n // 8)
    blocks = min(8, n // width)
    values = values[-blocks * width :]
    means = [math.fsum(values[i : i + width]) / width for i in range(0, len(values), width)]
    center = math.fsum(means) / blocks
    x = [i - (blocks - 1) / 2 for i in range(blocks)]
    xx = math.fsum(u * u for u in x)
    slope = math.fsum(u * (v - center) for u, v in zip(x, means)) / xx
    residual = math.fsum((v - center - u * slope) ** 2 for u, v in zip(x, means))
    stderr = math.sqrt(residual / ((blocks - 2) * xx))
    if stderr:
        persistence = 0.5 * math.erfc(slope / (stderr * math.sqrt(2)))
    else:
        persistence = float(slope < 0)
    return {
        "samples": len(values),
        "trend": "falling" if slope < 0 else "rising" if slope > 0 else "flat",
        "slope_per_update": slope / width,
        "stderr_per_update": stderr / width,
        "persistence": persistence,
    }
