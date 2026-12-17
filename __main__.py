"""Run with python -m AdamW from the project directory."""

import argparse
import json
import math
import sys
from pathlib import Path

import torch

from . import checkpoint, loss
from .train import DEFAULTS, train


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def nonnegative(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return n


def real(value):
    x = float(value)
    if not math.isfinite(x) or x < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return x


def parser():
    cli = argparse.ArgumentParser(description="WidAdamW streaming byte-language-model prototype")
    sub = cli.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="Train and export one resumable model integer")
    t.add_argument("corpus", type=Path, help="Text file or directory of .txt, .md and .text files")
    t.add_argument("--out", type=Path, help="New binary .wid checkpoint")
    t.add_argument(
        "--resume", type=Path, help="Resume this .wid file, updating it unless --out is set"
    )
    t.add_argument(
        "--epochs", type=positive, help="Total measured passes to complete, default next boundary"
    )
    t.add_argument(
        "--max-updates", type=positive, help="Limit new gradient evaluations in this invocation"
    )
    t.add_argument(
        "--forecast-epochs",
        type=positive,
        help="Also extrapolate an inference-only candidate to this total epoch",
    )
    t.add_argument(
        "--feedback-from",
        type=Path,
        metavar="FORECAST",
        help="Resume with this matching forecast's weights and the training checkpoint's AdamW state",
    )
    t.add_argument(
        "--feedback-every",
        type=nonnegative,
        metavar="N",
        help="Feed a fresh Wid forecast into AdamW after each N gradients (N >= 2, 0 disables)",
    )
    t.add_argument(
        "--loss-guidance",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use measured training loss to guide forecasts and feedback (default on)",
    )
    t.add_argument("--valid", type=Path, help="Separate validation file or directory")
    t.add_argument("--valid-windows", type=positive, default=128)
    t.add_argument(
        "--save-every", type=positive, default=1000, help="Save every N new gradients and on exit"
    )
    t.add_argument("--log-every", type=positive, default=50)
    help_text = {
        "batch": "Windows per gradient",
        "stride": "Batches per gradient after warmup, 1 for ordinary AdamW",
        "warmup": "Initial ordinary updates",
        "context": "Input bytes per window",
    }
    for key, default in DEFAULTS.items():
        cast = (
            real
            if isinstance(default, float)
            else nonnegative
            if key in ("warmup", "seed")
            else positive
        )
        name = "--" + key.replace("_", "-")
        opts = [name, "--batch-size"] if key == "batch" else [name]
        t.add_argument(
            *opts,
            dest=key,
            type=cast,
            help=f"{help_text.get(key, key)} (new run default {default})",
        )
    g = sub.add_parser("generate", help="Generate text using a standalone checkpoint")
    g.add_argument("checkpoint", type=Path)
    g.add_argument("--prompt", default="The ")
    g.add_argument("--bytes", type=nonnegative, default=200)
    g.add_argument("--temperature", type=real, default=0.7, help="Set 0 for greedy output")
    g.add_argument("--seed", type=nonnegative, default=42)
    info = sub.add_parser(
        "inspect", help="Verify a checkpoint and print its settings and work counts"
    )
    info.add_argument("checkpoint", type=Path)
    field = sub.add_parser("loss", help="Read just the training loss register")
    field.add_argument("checkpoint", type=Path)
    pull = sub.add_parser(
        "pull", help="Forecast from a training checkpoint without reading the corpus"
    )
    pull.add_argument("checkpoint", type=Path)
    pull.add_argument("--out", type=Path, required=True)
    pull.add_argument(
        "--epochs", type=positive, help="Forecast to this total epoch, default next boundary"
    )
    pull.add_argument("--loss-guidance", action=argparse.BooleanOptionalAction, default=True)
    export = sub.add_parser("export", help="Write a smaller model integer without optimizer state")
    export.add_argument("checkpoint", type=Path)
    export.add_argument("--out", type=Path, required=True)
    info.set_defaults(device="cpu")
    for cmd in (t, g):
        cmd.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0 or mps")
    for cmd in (t, g, info, export, field, pull):
        cmd.add_argument("--threads", type=positive, default=1, help="PyTorch CPU threads")
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    if getattr(args, "device", None) == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        if args.command == "train":
            train(args)
        elif args.command == "loss":
            register = checkpoint.read_loss_register(args.checkpoint)
            print(json.dumps(loss.summary(register), indent=2))
        elif args.command == "pull":
            report = checkpoint.pull(
                args.checkpoint, args.out, epochs=args.epochs, guided=args.loss_guidance
            )
            print(
                f"Saved {args.out} | inference-only forecast to step {report['target_logical']:,}"
                f" | {report['method']}"
            )
            if "loss_guidance" in report:
                print(json.dumps(report["loss_guidance"], indent=2))
        elif args.command == "export":
            checkpoint.export(args.checkpoint, args.out)
            print(f"Saved inference model {args.out}")
        else:
            model, meta, _, _ = checkpoint.load(args.checkpoint, device=args.device)
            if args.command == "inspect":
                meta["loss"] = loss.summary(meta.pop("loss_register"))
                print(json.dumps(meta, indent=2, ensure_ascii=False))
            else:
                print(f"Loaded {meta['kind']}", file=sys.stderr)
                text = model.generate(args.prompt, args.bytes, args.temperature, args.seed)
                print("".join(c if c.isprintable() or c in "\t\n" else "�" for c in text))
    except (ValueError, OSError, FloatingPointError, RuntimeError, OverflowError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
