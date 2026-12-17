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

from . import loss as loss_field
from .corpus import BalancedWindows
from .forecast import FeedbackCycle, project_saved
from .model import ByteLM
from .optimizer import WidAdamW, groups

LEGACY_MAGIC = b"WAD\x01"
MAGIC = b"WAD\x02"
U32 = struct.Struct(">I")
FIELD_BYTES = U32.size + loss_field.SIZE


def _field_bytes(register):
    data = register.to_bytes(loss_field.SIZE, "big")
    return U32.pack(crc32(data)) + data


def _decode_field(field):
    data = field[U32.size :]
    if len(field) != FIELD_BYTES or field[: U32.size] != U32.pack(crc32(data)):
        raise ValueError("Loss register checksum mismatch")
    return int.from_bytes(data, "big")


def read_loss_register(source):
    """Read the fixed field alone from a path or checkpoint integer. V1 had no field."""
    if isinstance(source, int):
        size = (source.bit_length() + 7) // 8
        if source <= 0 or size < 8:
            raise ValueError("Not a WidAdamW checkpoint")
        magic = (source >> (8 * (size - 4))).to_bytes(4, "big")
        # Mask first to avoid shifting the entire parameter payload.
        tail = source & ((1 << (8 * (FIELD_BYTES + U32.size))) - 1)
        field = (tail >> 32).to_bytes(FIELD_BYTES, "big")
    else:
        with Path(source).open("rb") as f:
            magic = f.read(4)
            size = f.seek(0, 2)
            if magic == MAGIC and size >= 8 + FIELD_BYTES + U32.size:
                f.seek(-FIELD_BYTES - U32.size, 2)
                field = f.read(FIELD_BYTES)
    if magic == LEGACY_MAGIC:
        return 0
    if magic != MAGIC or size < 8 + FIELD_BYTES + U32.size:
        raise ValueError("Invalid or truncated WidAdamW checkpoint")
    return _decode_field(field)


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


def _write(f, model, meta, opt=None, sampler=None):
    record = dict(meta, resumable=opt is not None)
    register = record.pop("loss_register", 0)
    if opt is not None:
        register = opt.loss_register
    field = _field_bytes(register)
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
    f.write(prefix)
    checksum = crc32(prefix)
    for tensor in _arrays(model, opt, sampler):
        array = tensor.detach().cpu().contiguous().numpy().astype("<f4", copy=False)
        if not np.isfinite(array).all():
            raise FloatingPointError("Refusing to save a nonfinite checkpoint")
        buf = memoryview(array).cast("B")
        f.write(buf)
        checksum = crc32(buf, checksum)
    f.write(field)
    f.write(U32.pack(crc32(field, checksum)))


def save(path, model, meta, opt=None, sampler=None):
    """Publish atomically. A failed or interrupted write leaves the old file intact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            _write(f, model, meta, opt, sampler)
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


def _forecast(source, epochs, guided):
    model, meta, opt, _ = load(source, training=True)
    progress = meta["progress"]
    batches = meta["batches_per_epoch"]
    if epochs is None:
        epochs = progress["logical"] // batches + 1
    report = project_saved(model, opt, progress, epochs * batches, guided=guided)
    meta.update(
        kind="geometric forecast",
        forecast=report,
        forecast_epochs=epochs,
        validation_nats=None,
        loss_guidance=guided,
    )
    return model, meta


def pull_integer(source, *, epochs=None, guided=True):
    """Forecast from a training checkpoint into a standalone integer in memory."""
    model, meta = _forecast(source, epochs, guided)
    with io.BytesIO() as buf:
        _write(buf, model, meta)
        return int.from_bytes(buf.getvalue(), "big")


def pull(source, destination, *, epochs=None, guided=True):
    """Read one training integer and write a distinct inference-only forecast."""
    if Path(destination).exists():
        raise ValueError(f"Output already exists at {destination}")
    model, meta = _forecast(source, epochs, guided)
    save(destination, model, meta)
    return meta["forecast"]


def _header(f):
    first = f.read(8)
    if len(first) != 8 or first[:4] not in (LEGACY_MAGIC, MAGIC):
        raise ValueError("Not a WidAdamW checkpoint")
    field_size = FIELD_BYTES if first[:4] == MAGIC else 0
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
    if f.seek(0, 2) != mark + 4 * length + field_size + U32.size:
        raise ValueError("Truncated checkpoint or invalid length")
    f.seek(mark)
    return meta, crc32(first + header), field_size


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
        meta, checksum, field_size = _header(f)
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
        field = f.read(field_size)
        if f.read(4) != U32.pack(crc32(field, checksum)):
            raise ValueError("Checkpoint checksum mismatch")
        register = _decode_field(field) if field_size else 0
        meta["loss_register"] = register
        if training:
            optimizer.loss_register = register
    model.train(training)
    return model, meta, optimizer, sampler
