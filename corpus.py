"""Seekable UTF-8 byte stream. No vocabulary scan or per-token index."""

import math
import random
from bisect import bisect_right
from hashlib import sha256
from pathlib import Path

import numpy as np


class Corpus:
    """A file, or sorted text shards joined by single newline bytes."""

    def __init__(self, path):
        path = Path(path)
        paths = (
            sorted(
                p
                for p in path.rglob("*")
                if p.is_file() and p.suffix.lower() in (".txt", ".md", ".text")
            )
            if path.is_dir()
            else [path]
        )
        self.files, self.starts = [], []
        self.size = 0
        self._active = self._stream = None
        fingerprint = sha256()
        for p in paths:
            stat = p.stat()
            if stat.st_size == 0:
                continue
            if self.files:
                self.size += 1
            self.starts.append(self.size)
            self.files.append(p)
            self.size += stat.st_size
            info = (str(p.resolve()), stat.st_size, stat.st_mtime_ns)
            fingerprint.update(repr(info).encode("utf-8"))
        if self.size < 2:
            raise ValueError(
                "Expected at least two bytes of text in a file or directory of text shards"
            )
        self.identity = fingerprint.hexdigest()

    def close(self):
        if self._stream is not None:
            self._stream.close()
        self._stream = self._active = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def read(self, start, length):
        if start < 0 or length < 0 or start + length > self.size:
            raise ValueError("Read outside corpus")
        buf = bytearray()
        while len(buf) < length:
            i = bisect_right(self.starts, start) - 1
            stop = self.starts[i + 1] - 1 if i + 1 < len(self.starts) else self.size
            if start == stop:
                buf.append(10)
                start += 1
                continue
            if self._active != i:
                self.close()
                self._stream = self.files[i].open("rb")
                self._active = i
            self._stream.seek(start - self.starts[i])
            count = min(stop - start, length - len(buf))
            block = self._stream.read(count)
            if len(block) != count:
                raise OSError("Corpus changed during training")
            buf.extend(block)
            start += count
        return buf

    def batches(self, batch, context):
        return (self.size - 2) // (batch * context) + 1

    def block(self, epoch, cursor, span, cfg):
        batch, length = cfg["batch"], cfg["context"]
        steps = self.batches(batch, length)
        if not 0 <= cursor < cursor + span <= steps:
            raise ValueError("Block crosses an epoch boundary")
        # A coprime jump visits every batch once without allocating a shuffle
        # table proportional to the size of the file.
        rng = random.Random(cfg["seed"] + epoch)
        offset = rng.randrange(steps)
        jump = rng.randrange(1, steps + 1)
        while math.gcd(jump, steps) != 1:
            jump = jump % steps + 1
        rows = []
        for j in range(cursor, cursor + span):
            start = ((offset + jump * j) % steps) * batch * length
            count = min(self.size - start - 1, batch * length)
            raw = self.read(start, count + 1)
            n = (count + length - 1) // length
            tokens = np.full(n * length + 1, -100, dtype=np.int64)
            tokens[: count + 1] = np.frombuffer(raw, dtype=np.uint8)
            rows.append(np.lib.stride_tricks.sliding_window_view(tokens, length + 1)[::length])
        return np.concatenate(rows, axis=0)


class BalancedWindows:
    """Track n-gram count discrepancies over a bounded window of candidates."""

    def __init__(self):
        self.carry = np.zeros(256 + 512 + 512, dtype=np.float32)

    def select(self, windows, count):
        n = len(windows)
        if n <= count:
            return windows
        features = []
        idx = np.arange(n)[:, None]
        codes = windows
        for degree, bins in enumerate((256, 512, 512), start=1):
            if degree > 1:
                codes = codes[:, :-1] * 256 + windows[:, degree - 1 :]
            cols = codes if degree == 1 else ((codes * 2654435761) >> 16) % bins
            good = windows[:, degree - 1 :] >= 0
            keys = (idx * bins + cols)[good]
            feat = np.bincount(keys, minlength=n * bins).reshape(n, bins).astype(np.float32)
            # Standardize within this block so no future corpus scan is needed.
            feat -= feat.mean(0)
            feat /= np.sqrt(feat.std(0) + 0.05)
            features.append(feat / max(1.0e-8, float(np.linalg.norm(feat))))
        x = np.concatenate(features, axis=1)
        wanted = self.carry * 0.97 + x.sum(0) * (count / n)
        # Compute only the columns of the Gram matrix that are used.
        err = np.einsum("ij,ij->i", x, x) - 2 * np.einsum("ij,j->i", x, wanted)
        chosen = []
        for _ in range(count):
            k = err.argmin()
            chosen.append(k)
            err += 2 * np.einsum("ij,j->i", x, x[k])
            err[k] = np.inf
        self.carry = wanted - x[chosen].sum(0)
        return windows[chosen]


def validation_windows(corpus, context, count):
    """Evenly sample fixed next-byte windows from the separate validation file."""
    length = min(context, corpus.size - 1)
    n = min(count, (corpus.size - 1) // length)
    rows = [
        np.frombuffer(
            corpus.read(i * (corpus.size - 1 - length) // max(n - 1, 1), length + 1), dtype=np.uint8
        )
        for i in range(n)
    ]
    return np.stack(rows).astype(np.int64)
