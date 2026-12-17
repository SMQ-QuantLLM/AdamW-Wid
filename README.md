# Wid AdamW

This prototype trains a small causal Transformer on text and saves an early checkpoint you can use immediately. It supports a single seekable file or a directory of text shards. A run can stop after a fixed number of backward passes, even partway through the first epoch.

**The useful shortcut in our tests was sharing a gradient across several batches.** Wid computes the AdamW decay coefficients for that block. Estimating the missing gradients introduces error. A separate long-range forecast can extrapolate the weights to a large epoch number. It cannot recover the exact result of unseen training.

## Train and take an early checkpoint

Run from the project root with the project's PyTorch and NumPy dependencies installed. Replace `data/train` with your text file or directory. Keep validation text outside the training directory, or omit `--valid`.

```bash
python3 -m AdamW train data/train --valid data/valid.txt --out runs/early.wid \
    --stride 4 --max-updates 1000 --save-every 100
```

This runs until the first corpus pass finishes or 1,000 gradients have been evaluated, whichever comes first. Each save replaces the last complete file atomically. Press Ctrl+C once to finish the current block and save. A fresh run refuses to overwrite an existing checkpoint.

```bash
python3 -m AdamW inspect runs/early.wid
python3 -m AdamW export runs/early.wid --out runs/model.wid
python3 -m AdamW generate runs/model.wid --prompt "The " --bytes 120
python3 -m AdamW train data/train --resume runs/early.wid --epochs 2 --valid data/valid.txt
```

Resume restores the model, both AdamW moments, the window selection state and the position in the corpus. It checks file paths, sizes and modification times. Keep the same training files in place. The epoch count is a total and the update limit applies to the current invocation. To keep the original checkpoint, add a fresh `--out` when resuming.

## Test a distant forecast

```bash
python3 -m AdamW train data/train --valid data/valid.txt --out runs/trial.wid \
    --max-updates 1000 --forecast-epochs 1000000000000
python3 -m AdamW inspect runs/trial.forecast.wid
```

- `trial.wid` is the resumable checkpoint at the last completed block.
- `trial.forecast.wid` is an inference-only estimate. Compare its `validation_nats` with the training checkpoint. Lower is better.
- `--epochs` schedules real corpus passes. Use `--forecast-epochs` for the hypothetical horizon. The forecast needs at least two actual updates and a horizon beyond the scheduled passes.

The forecast measures how each tensor moved over two intervals, keeping two extra copies of the parameters in CPU memory. It fits a decay ratio to the component of the second change along the first, accounting for interval length. It only extends motion with a rounded ratio strictly between zero and one. For a last displacement Δ and ratio r, the estimated change over k more intervals is Δ × r(1 − rᵏ)/(1 − r). Small powers come from Wid and repeated squaring handles long horizons. The series saturates. Increasing the horizon supplies no new observations about the missing gradients.

## How a training block works

The default model has two layers, width 64, four attention heads, a 64-byte context and a 256-byte vocabulary. It consumes raw bytes without a tokenizer training pass. Use `--width`, `--layers`, `--heads`, `--context` and `--batch` to change the size. Device selection defaults to CUDA when available and CPU otherwise. The tests below ran on CPU.

1. The reader records one entry per file. In a directory it sorts nonempty `.txt`, `.text` and `.md` shards and inserts a newline between them. A seeded permutation visits every batch once per completed pass. Memory for the reader scales with file count and block size. Scanning all bytes still takes time proportional to corpus size.
2. The first eight updates use ordinary AdamW. With the default stride of four, the next block usually contains 64 candidate windows. The selector picks 16 that approximate the block's byte, byte-pair and byte-triple frequencies. It carries forward the discrepancies so later selections can compensate.
3. The optimizer estimates the midpoint from its current moments, evaluates one gradient there and restores the original weights. It calls the engine's `_coupled_inverse` to obtain powers of β₁, β₂ and the weight decay factor from one packed integer. It caches these coefficients by rates and block length.
4. For each position j the first moment is β₁ʲm + (1 − β₁ʲ)g. The second moment uses β₂ and g². The optimizer combines the bias-corrected changes, including weight decay, and damps the change by layer using the [earlier text experiments](../work/wid_step/text_training/adamw/feedback/refine.py). Treating g as constant is approximate. Use `--stride 1` for ordinary AdamW. Keep strides small because larger strides increase both the working set and the number of moment calculations.

`inspect` reports **examined** next-byte targets in the candidate windows, **trained** targets selected for backpropagation, **updates** actual gradients and **logical** batch positions covered. A completed pass examines all the targets. Only the selected windows contribute gradients.

## Read the model as one integer

A `.wid` file holds one unsigned big-endian integer in binary. It contains a versioned header, float32 tensor bytes and a CRC32 checksum. Training checkpoints include the resume state. Exporting leaves the model and metadata. No trajectory, original text or hash lookup is needed for generation.

```python
from AdamW import checkpoint

value = checkpoint.as_integer("work/wid_step/adamw_prototype/demo.model.wid")
model, metadata, _, _ = checkpoint.load(value)
print(model.generate("Wid ", 64, temperature=0.7, seed=42))
```

For larger models use `checkpoint.load(path)` to stream tensor bytes directly. Materializing a Python integer requires additional memory proportional to checkpoint size.

## Measured results

The [three-seed benchmark](../work/wid_step/adamw_prototype/results.json) used a 34,560-parameter model, one CPU thread, and four passes over the Wid README. Validation used 128 windows from the separate project README. The texts are small and related. Times include the training loop, validation and saving the resumable checkpoint. They exclude startup and the optional final extrapolation.

| Run | Backward passes | Mean seconds | Validation nats per byte ↓ |
| --- | ---: | ---: | ---: |
| Ordinary AdamW, matched gradient budget | 70 | 0.243 | 3.244 |
| Wid AdamW, stride four | 70 | 0.383 | 2.817 |
| Ordinary AdamW, all four passes | 248 | 0.862 | 2.773 |

The block run used 72% fewer gradients and finished about 2.25× faster than the full run. It spent more time per gradient. The trillion-epoch forecast scored **2.890**, worse than the block checkpoint. These results support a speed and accuracy tradeoff on this example. They do not establish an exponential training speedup.

A separate reader check scanned all 1,073,741,823 next-byte targets in a 1 GiB file of repeated text. Peak allocations traced during that scan were 6.27 MiB, excluding model memory and process startup. A separate 128-update training run on the same file examined 499,712 targets, backpropagated through 131,072 and reloaded the checkpoint from its integer. This tested early stopping on a large file.

The [demo folder](../work/wid_step/adamw_prototype/) contains the seed-42 training checkpoint, model-only export and forecast. The demo was trained on 31 KiB of text, so generated text is rudimentary. Rerun the benchmark or tests from the project root.

```bash
python3 -m work.wid_step.adamw_prototype.benchmark
python3 -m unittest discover -s tests -p 'test_wid_adamw.py'
```
