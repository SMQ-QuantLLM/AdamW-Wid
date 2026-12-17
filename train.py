"""Train on streaming text and publish an early, resumable checkpoint."""

import json
import signal
import threading
from contextlib import ExitStack
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from . import checkpoint
from .corpus import BalancedWindows, Corpus, validation_windows
from .forecast import EpochForecast, FeedbackCycle, record_feedback
from .model import ByteLM

DEFAULTS = {
    "context": 64,
    "width": 64,
    "heads": 4,
    "layers": 2,
    "batch": 16,
    "lr": 0.003,
    "weight_decay": 0.01,
    "warmup": 8,
    "stride": 4,
    "seed": 42,
}


def planned_calls(start, epochs, batches, cfg):
    """Count actual gradient evaluations to an epoch boundary without a schedule."""
    end = epochs * batches
    warm = max(0, min(end, cfg["warmup"]) - start)
    full, partial = divmod(end - start - warm, batches)
    k = cfg["stride"]
    return warm + full * ((batches + k - 1) // k) + (partial + k - 1) // k


def tensors(rows, device):
    tokens = torch.from_numpy(rows).to(device)
    return tokens[:, :-1].clamp_min(0), tokens[:, 1:]


@torch.no_grad()
def validate(model, rows, cfg, device):
    if rows is None:
        return None
    model.eval()
    try:
        total = 0.0
        for i in range(0, len(rows), cfg["batch"]):
            x, y = tensors(rows[i : i + cfg["batch"]], device)
            total += F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction="sum").item()
        return total / (len(rows) * (rows.shape[1] - 1))
    finally:
        model.train()


def _check_output(path, source, resume=None):
    if path.exists() and (not resume or not path.samefile(resume)):
        raise ValueError(f"Output already exists at {path}. Use --resume or choose a new output.")
    if (
        source.is_dir()
        and path.resolve().is_relative_to(source.resolve())
        and path.suffix.lower() in (".txt", ".md", ".text")
    ):
        raise ValueError("Use a .wid extension to keep training data separate from checkpoints")


def _apply_forecast(source, model, meta):
    """Copy forecast weights in place, retaining AdamW's parameter and moment references."""
    predicted, candidate, _, _ = checkpoint.load(source)
    if candidate.get("kind") != "geometric forecast" or candidate["resumable"]:
        raise ValueError("--feedback-from requires a geometric forecast")
    for key in ("config", "corpus_id", "progress", "feedback", "loss_register"):
        if candidate.get(key) != meta.get(key):
            raise ValueError(f"Forecast does not match the training checkpoint's {key}")
    report = candidate["forecast"]
    step = meta["progress"]["logical"]
    if report["observations"][-1] != step or report["target_logical"] <= step:
        raise ValueError("Forecast does not start from the current logical step")
    model.load_state_dict(predicted.state_dict())
    record_feedback(meta, report)


def train(args):
    with ExitStack() as stack:
        corpus = stack.enter_context(Corpus(args.corpus))
        if not args.out and not args.resume:
            raise ValueError("Supply --out for a new run")
        path = args.out or args.resume
        _check_output(path, args.corpus, args.resume)
        forecast_path = path.with_name(path.stem + ".forecast.wid")
        if args.resume:
            model, meta, opt, sampler = checkpoint.load(
                args.resume, device=args.device, training=True
            )
            cfg = meta["config"]
            if corpus.identity != meta["corpus_id"]:
                raise ValueError("Corpus paths, sizes or timestamps changed since the saved run")
            for key in DEFAULTS:
                if getattr(args, key) not in (None, cfg[key]):
                    raise ValueError(f"Resume uses saved setting {key}={cfg[key]}")
        else:
            cfg = {
                k: v if getattr(args, k) is None else getattr(args, k) for k, v in DEFAULTS.items()
            }
            if cfg["width"] % cfg["heads"]:
                raise ValueError("Model width must be divisible by the attention head count")
            torch.manual_seed(cfg["seed"])
            model = ByteLM(cfg).to(args.device)
            opt = checkpoint.optimizer_for(model, cfg)
            sampler = BalancedWindows()
            meta = {
                "config": cfg,
                "corpus_id": corpus.identity,
                "corpus_bytes": corpus.size,
                "parameters": sum(p.numel() for p in model.parameters()),
                "progress": {"updates": 0, "logical": 0, "examined": 0, "trained": 0},
            }
        prog = meta["progress"]
        if args.feedback_from:
            if not args.resume:
                raise ValueError("--feedback-from requires --resume with the source checkpoint")
            _apply_forecast(args.feedback_from, model, meta)
        guided = (
            meta.get("loss_guidance", True) if args.loss_guidance is None else args.loss_guidance
        )
        meta["loss_guidance"] = guided
        cycle = getattr(opt, "feedback_cycle", None)
        if args.feedback_every == 1:
            raise ValueError("--feedback-every requires at least two updates, or 0 to disable")
        every = args.feedback_every
        if every is None:
            every = cycle.every if cycle else 0
        if args.feedback_from or not cycle or cycle.every != every:
            cycle = FeedbackCycle(every, prog["updates"]) if every else None
        opt.feedback_cycle = cycle
        batch, ctx = cfg["batch"], cfg["context"]
        steps = corpus.batches(batch, ctx)
        meta["batches_per_epoch"] = steps
        epochs = args.epochs if args.epochs is not None else prog["logical"] // steps + 1
        if epochs * steps <= prog["logical"]:
            raise ValueError("--epochs must be beyond the measured position in the checkpoint")
        calls = planned_calls(prog["logical"], epochs, steps, cfg)
        if args.max_updates is not None:
            calls = min(calls, args.max_updates)
        projection = None
        if args.forecast_epochs:
            # A short run can forecast its own epoch even when --epochs defaults to 1.
            if args.forecast_epochs * steps <= prog["logical"] or calls >= planned_calls(
                prog["logical"], args.forecast_epochs, steps, cfg
            ):
                raise ValueError("--forecast-epochs must be beyond the planned training updates")
            _check_output(forecast_path, args.corpus)
            projection = EpochForecast(calls)
            projection.observe(model, 0, prog["logical"])
        validation = None
        if args.valid:
            valid = stack.enter_context(Corpus(args.valid))
            training_files = {x.resolve() for x in corpus.files}
            if any(p.resolve() in training_files for p in valid.files):
                raise ValueError("Use validation text outside the training files")
            validation = validation_windows(valid, ctx, args.valid_windows)
        stopped = threading.Event()
        if threading.current_thread() is threading.main_thread():
            old = signal.signal(signal.SIGINT, lambda *_: stopped.set())
            stack.callback(signal.signal, signal.SIGINT, old)
        print(
            f"Training {meta['parameters']:,} parameters on {corpus.size:,} bytes "
            f"from {len(corpus.files):,} files. Planned gradient evaluations {calls:,}.",
            flush=True,
        )
        started = perf_counter()
        sum_loss, count = 0.0, 0
        model.train()
        for call in range(1, calls + 1):
            if cycle:
                cycle.before_update(
                    model, meta, loss_register=opt.loss_register if guided else None
                )
            epoch, offset = divmod(prog["logical"], steps)
            span = 1 if prog["logical"] < cfg["warmup"] else min(cfg["stride"], steps - offset)
            rows = corpus.block(epoch, offset, span, cfg)
            picked = sampler.select(rows, batch)
            x, y = tensors(picked, args.device)

            def closure(x=x, y=y):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite loss. Last saved checkpoint is unchanged.")
                loss.backward()
                return loss.detach()

            loss = opt.step(closure, span=span)
            used = int(np.count_nonzero(picked[:, 1:] >= 0))
            prog["trained"] += used
            prog["examined"] += int(np.count_nonzero(rows[:, 1:] >= 0))
            prog["logical"] += span
            prog["updates"] += 1
            sum_loss += loss.item() * used
            count += used
            if projection:
                projection.observe(model, call, prog["logical"])
            finished = call == calls or stopped.is_set()
            if finished or call % args.log_every == 0:
                print(
                    f"Gradients {prog['updates']:,} | logical steps {prog['logical']:,} | "
                    f"loss {sum_loss / count:.4f} | {perf_counter() - started:.2f} s",
                    flush=True,
                )
                sum_loss, count = 0.0, 0
            if finished or call % args.save_every == 0:
                meta["validation_nats"] = validate(model, validation, cfg, args.device)
                meta["kind"] = (
                    "measured" if prog["logical"] == prog["updates"] else "block estimate"
                )
                if meta.get("feedback", {}).get("count"):
                    meta["kind"] = "forecast feedback"
                checkpoint.save(path, model, meta, opt, sampler)
                print(
                    f"Saved {path} | {meta['kind']} | validation {meta['validation_nats']}",
                    flush=True,
                )
            if finished:
                break
        measured = dict(
            prog,
            completed_passes=prog["logical"] // steps,
            validation_nats=meta["validation_nats"],
            seconds=perf_counter() - started,
        )
        print(json.dumps(measured, sort_keys=True), flush=True)
        if projection and not stopped.is_set():
            # Pull the measured field from the published integer, not validation data.
            register = checkpoint.read_loss_register(path)
            report = projection.project(
                model,
                prog["logical"],
                steps * args.forecast_epochs,
                loss_register=register if guided else None,
            )
            projected = validate(model, validation, cfg, args.device)
            candidate = dict(
                meta,
                kind="geometric forecast",
                loss_register=register,
                forecast=report,
                forecast_epochs=args.forecast_epochs,
                validation_nats=projected,
            )
            checkpoint.save(forecast_path, model, candidate)
            changed = sum(t["gain"] > 0 for t in report["tensors"].values())
            print(
                f"Saved {forecast_path} | inference-only forecast to epoch {args.forecast_epochs:,} "
                f"| {changed} tensors extrapolated | validation {projected}",
                flush=True,
            )
            if projected is not None and projected > meta["validation_nats"]:
                print(
                    "Forecast validation loss increased. Prefer the resumable checkpoint.",
                    flush=True,
                )
        return measured
