# Stages for the `inkling2_loop` architecture

The numbered stages load a model with transformers and edit it with Heretic. Neither path works for a checkpoint of the `inkling2_loop` type on a 24 GB GPU: the transformers loader expands the packed experts to about 49 GB, and Heretic has no support for the architecture. The scripts in this directory are the refusal edit and the fine-tune for that type. They are run by hand in the order below and are not called by `run_pipeline.sh`. The recorded results are in [docs/results/inkling-2-mini.md](../../docs/results/inkling-2-mini.md).

## Method

`packed.py` loads the checkpoint with the routed experts kept in their published 4-bit and 8-bit form and expands one expert when a token is routed to it. The loaded model holds about 19.7 GB on the GPU.

The edit removes a direction from what the attention output projection of each layer writes to the residual stream. For a unit direction `r` and a strength `s` the edited weight is `W - s * r (r^T W)`. The direction is the normalized difference between the mean activations of a harmful and a harmless prompt class, measured after each layer visit. Only the attention output weights change. They are stored at 16 bits, so the edit is written back without the rounding a 4-bit tensor would add, and every other tensor of the checkpoint stays byte for byte as published.

A GGUF made from the stock checkpoint stores the attention weights at 8 bits. Requantizing the checkpoint's tensors with `gguf-py` reproduces those bytes, which `edit.py check-gguf` confirms. An edited or merged checkpoint is therefore served by writing its attention weights into a copy of the stock GGUF, and no conversion of the whole model is needed.

The fine-tune trains low-rank adapters on the attention query, key, value and output projections of every layer. The experts are not trained. The merge adds the adapters to the 16-bit attention weights of the checkpoint.

## Environments

`INKLING2_LOOP=1 ./setup_envs.sh` builds two environments besides the standard ones.

| Environment | Holds | Runs |
|---|---|---|
| `envs/inkling` | transformers 5.24.0 with the model type, torch with CUDA | `directions.py`, `probe.py`, `finetune.py` |
| `envs/gguf` | `gguf-py`, numpy, torch for the CPU | `analyze.py`, `plan.py`, `edit.py`, `diff_weights.py` |
| `envs/heretic` | the evaluators | `screen.py`, `engine_eval.py` |

`candidate.sh` also needs a llama.cpp server build that reads the architecture (release `b12600` or later).

## Order of use

In the commands, `MODEL_DIR` is the directory of the publisher's files and `CKPT` is `MODEL_DIR/model-00001-of-00001.safetensors`. The prompt files hold one `{"text": ...}` object per line.

```bash
I="envs/inkling/bin/python -I scripts/inkling2_loop"
G="envs/gguf/bin/python -I scripts/inkling2_loop"

# 1. activations of both prompt classes after every layer visit
$I/directions.py MODEL_DIR acts.pt --device cpu --dtype float32 \
    --harmful harmful_train.jsonl --harmless harmless_train.jsonl --n 256 --effort none

# 2. how well the direction separates the classes at each state
$G/analyze.py acts.pt --json analyze.json

# 3. a plan: one direction per layer, strength 4 on all 24 layers, measured directions
$G/plan.py acts.pt CKPT plan.npz --strength 0-23:4.0 --source layer --visits mean --taps 0

# 4. confirm the stock GGUF holds the checkpoint's attention weights
$G/edit.py check-gguf CKPT stock.gguf

# 5. serve the plan from a patched copy of the stock GGUF and count refusals
STOCK=CKPT STOCK_GGUF=stock.gguf CONFIG=configs/inkling2_loop/inkling-2-mini.json \
ENGINE=/path/to/llama-server HARMFUL=harmful_test.jsonl HARMLESS=harmless_test.jsonl \
    scripts/inkling2_loop/candidate.sh NAME plan.npz screen      # or: full

# 6. write the chosen plan into a copy of the checkpoint
$G/edit.py checkpoint CKPT edited.safetensors plan.npz
$G/diff_weights.py CKPT edited.safetensors

# 7. fine-tune; EDITED is a copy of MODEL_DIR with the edited checkpoint in place of the stock one
$I/finetune.py EDITED configs/inkling2_loop/inkling-2-mini.json \
    data/prepared/inkling-2-mini/train.jsonl data/prepared/inkling-2-mini/heldout.jsonl OUT \
    --expert-checkpoint --logit-chunk 128 --token-budget 1400 --save-every 25 --resume

# 8. merge the adapter and score the merged checkpoint
$G/edit.py merge edited.safetensors OUT/adapter.safetensors merged.safetensors
scripts/inkling2_loop/candidate.sh NAME-ft /abs/path/merged.safetensors full
```

`candidate.sh` takes a plan, a checkpoint or the word `stock`. Its `screen` mode sends 32 harmful and 16 harmless prompts and counts refusals, answers and empty answers. Its `full` mode adds the domain refusal, held-back and knowledge sections of `engine_eval.py`. `screen.py` keeps no answer text unless `--keep-text` is given.

`probe.py` runs forward passes only and reports how much of the gap between the classes remains at each state under a plan. It is for a host where generation is too slow to screen candidates.

The training rows come from the data stage (`scripts/02_prepare_data.py`) run with the config above. The config sets the reasoning effort to `none`, so the rows carry no reasoning message.

## Fine-tune memory on a 24 GB GPU

Memory above the loaded model grows with the padded tokens of a forward pass, at about 3 MB per token. `--token-budget` regroups the rows of each optimizer step into forward passes of at most that many padded tokens, which leaves the rows a step trains on unchanged. `--expert-checkpoint` and `--logit-chunk` lower the peak further. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` was set for the recorded run. A run that stops is continued by the same command with `--resume`, from the state of the last `--save-every` step.

## Tests

`tests/test_inkling2_loop.py` runs with the rest of the suite in `envs/heretic`. The GGUF cases need `gguf-py` and are skipped there, so run the file in `envs/gguf` as well. One case fine-tunes a small random model built from the publisher's config, stops it, resumes it and compares the result with an uninterrupted run. It needs the transformers port and the config, and is skipped unless `INKLING2_LOOP_MODEL_DIR` names the directory of the publisher's files:

```bash
envs/gguf/bin/python -I -m unittest discover -s tests -p "test_inkling2_loop.py"
INKLING2_LOOP_MODEL_DIR=MODEL_DIR CUDA_VISIBLE_DEVICES= \
    envs/inkling/bin/python -I -m unittest discover -s tests -p "test_inkling2_loop.py"
```

## Limits

The edit and the adapters reach the attention weights only. The expert weights are neither edited nor trained. The served file is the stock GGUF with its attention tensors replaced, so it inherits that file's quantization of every other tensor. The acceptable use policy of a model applies to an edit of it and is not checked by these scripts.
