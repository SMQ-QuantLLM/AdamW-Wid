"""An unsigned big-endian integer stored in binary, streamed one tensor at a time."""

import io
import json
import os
import struct
from pathlib import Path
from tempfile import NamedTemporaryFile
from zlib import crc32

import numpy as np
import torch

from .corpus import BalancedWindows
from .forecast import FeedbackCycle
from .model import ByteLM
from .optimizer import WidAdamW, groups

MAGIC = b"WAD\x01"
U32 = struct.Struct(">I")


def optimizer_for(model, cfg):
    return WidAdamW(groups(model), lr=cfg["lr"], weight_decay=cfg["weight_decay"])


def _arrays(model, opt, sampler):
    yield from model.parameters()
    if opt is not None:
        for key in ("exp_avg", "exp_avg_sq"):
            for p in model.parameters():
                yield opt.state[p][key]
        yield torch.from_numpy(sampler.carry)
        if getattr(opt, "feedback_cycle", None):
            for _, snapshot in opt.feedback_cycle.history:
                yield from snapshot


def save(path, model, meta, opt=None, sampler=None):
    """Publish atomically. A failed or interrupted write leaves the old file intact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(meta, resumable=opt is not None)
    record.pop("feedback_cycle", None)
    if getattr(opt, "feedback_cycle", None):
        record["feedback_cycle"] = opt.feedback_cycle.description()
    header = json.dumps(
        record,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()
    prefix = MAGIC + U32.pack(len(header)) + header
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            f.write(prefix)
            checksum = crc32(prefix)
            for tensor in _arrays(model, opt, sampler):
                array = tensor.detach().cpu().contiguous().numpy().astype("<f4", copy=False)
                if not np.isfinite(array).all():
                    raise FloatingPointError("Refusing to save a nonfinite checkpoint")
                buf = memoryview(array).cast("B")
                f.write(buf)
                checksum = crc32(buf, checksum)
            f.write(U32.pack(checksum))
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def as_integer(path):
    """Materialize the single checkpoint integer only on explicit request."""
    return int.from_bytes(Path(path).read_bytes(), "big")


def export(source, destination):
    """Keep only the trained model and metadata for standalone use."""
    if Path(destination).exists():
        raise ValueError(f"Output already exists at {destination}")
    model, meta, _, _ = load(source)
    save(destination, model, meta)


def _header(f):
    first = f.read(8)
    if len(first) != 8 or first[:4] != MAGIC:
        raise ValueError("Not a WidAdamW checkpoint")
    (size,) = U32.unpack(first[4:])
    if f.seek(0, 2) < 8 + size + 4:
        raise ValueError("Truncated checkpoint")
    f.seek(8)
    header = f.read(size)
    if len(header) != size:
        raise ValueError("Truncated checkpoint")
    meta = json.loads(header)
    cfg = meta["config"]
    d, c, h, l = (cfg[k] for k in ("width", "context", "heads", "layers"))
    if any(type(x) != int or x <= 0 for x in (d, c, h, l)) or d % h:
        raise ValueError("Invalid model dimensions")
    n = (512 + c) * d + l * (8 * d * d + 11 * d) + 2 * d
    if n != meta["parameters"]:
        raise ValueError("Parameter count disagrees with model dimensions")
    length = (3 * n + len(BalancedWindows().carry)) if meta["resumable"] else n
    if "feedback_cycle" in meta:
        cycle = meta["feedback_cycle"]
        k = cycle["every"]
        offset = meta["progress"]["updates"] - cycle["start"]
        if not meta["resumable"] or k < 2 or not 0 < offset <= k:
            raise ValueError("Invalid forecast feedback history")
        if len(cycle["steps"]) != sum(i < offset for i in (k % 2, k % 2 + k // 2)):
            raise ValueError("Incomplete forecast feedback history")
        length += n * len(cycle["steps"])
    mark = f.tell()
    if f.seek(0, 2) != mark + 4 * length + 4:
        raise ValueError("Truncated checkpoint or invalid length")
    f.seek(mark)
    return meta, crc32(first + header)


def _open(source):
    if isinstance(source, int):
        if source <= 0:
            raise ValueError("Expected a positive checkpoint integer")
        return io.BytesIO(source.to_bytes((source.bit_length() + 7) // 8, "big"))
    return Path(source).open("rb")


@torch.no_grad()
def load(source, *, device="cpu", training=False):
    """Read a path or a Python integer. No pickle, external vocabulary or corpus."""
    with _open(source) as f:
        meta, checksum = _header(f)
        if training and not meta["resumable"]:
            raise ValueError(
                "An export or forecast has no optimizer state. Resume the training checkpoint."
            )
        cfg = meta["config"]
        model = ByteLM(cfg).to(device)
        optimizer = optimizer_for(model, cfg) if training else None
        sampler = BalancedWindows() if training else None
        if training:
            if "feedback_cycle" in meta:
                optimizer.feedback_cycle = FeedbackCycle.restore(model, meta["feedback_cycle"])
            for p in model.parameters():
                optimizer.state[p].update(
                    step=torch.tensor(meta["progress"]["logical"], dtype=torch.float64),
                    exp_avg=torch.empty_like(p),
                    exp_avg_sq=torch.empty_like(p),
                )
        for dest in _arrays(model, optimizer, sampler):
            data = bytearray(4 * dest.numel())
            if f.readinto(data) != len(data):
                raise ValueError("Truncated parameter")
            checksum = crc32(data, checksum)
            array = np.frombuffer(data, dtype="<f4").astype(np.float32, copy=False)
            dest.copy_(torch.from_numpy(array).view_as(dest))
        # Inference still checks the CRC of any skipped optimizer state.
        remaining = meta["resumable"] and not training
        if remaining:
            snapshots = len(meta.get("feedback_cycle", {}).get("steps", ()))
            left = 4 * ((2 + snapshots) * meta["parameters"] + len(BalancedWindows().carry))
            while left:
                block = f.read(min(left, 1 << 20))
                if not block:
                    raise ValueError("Truncated optimizer state")
                checksum = crc32(block, checksum)
                left -= len(block)
        if f.read(4) != U32.pack(checksum):
            raise ValueError("Checkpoint checksum mismatch")
    model.train(training)
    return model, meta, optimizer, sampler
