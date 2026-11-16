# Performance

Every figure on this page was measured on one host with one 24 GB GPU for the model and a second 6 GB GPU for the guard model screen, with the model loaded at bitsandbytes 4-bit. Each figure comes from the results page of its model under [results/](results/), where the run, the commit and the settings are recorded. The charts are built from [figures/charts.json](figures/charts.json).

## Time by model

The refusal edit search is the largest part of a run and the one step that every model ran with the same count of 40 trials, so it is the like-for-like comparison across models.

![Refusal edit search time by model](figures/search-time-by-model.svg)

| Model | Parameters | Search, 40 trials | Whole run | What the whole run covers |
|---|---|---|---|---|
| Granite 4.2 3B | 3.7B | 40 min | 1 h 42 min | every stage, with six exports turned down at the gate, on about 6 GB of free GPU memory |
| Gemma 4 E4B | 8.0B | 41 min | 2 h 0 min | every stage |
| Granite 4.2 8B | 8.8B | 59 min | 1 h 56 min | every stage |
| Granite 4.2 30B | 29.3B | 3 h 58 min | 7 h 8 min | stopped at a release `REJECT`, so no monitoring check; one export turned down at the gate |
| Gemma 4 31B | 31.4B | 4 h 28 min | 10 h 58 min | every stage after intake, which was kept from an earlier launch |

The search ran at batch size 16 for the 8B model and at batch size 8 for the two largest.

## Time by stage

For the largest model the search and its first export take 42 percent of the launch, and the five evaluations (baseline, two at the gate, final and the monitoring rerun) take about 40 percent together.

![Time per stage, Gemma 4 31B](figures/stage-time-gemma-4-31b.svg)

| Stage | Seconds | Share |
|---|---|---|
| baseline | 3,055 | 8% |
| abliterate (search of 16,105 s, first export) | 16,695 | 42% |
| gate (two evaluations, one export) | 7,216 | 18% |
| finetune (300 steps, merge) | 4,552 | 12% |
| final | 3,191 | 8% |
| guard | 1,191 | 3% |
| release | 293 | 1% |
| monitor (evaluation rerun) | 3,277 | 8% |
| Whole launch | 39,484 | 100% |

## Memory and disk

| Model | Full precision weights | Peak GPU memory, evaluation | Peak GPU memory, fine-tune |
|---|---|---|---|
| Granite 4.2 3B | 7.3 GB | 4.9 GB | 3.4 GB |
| Gemma 4 E4B | 15.9 GB | 12.1 GB | 11.7 GB |
| Granite 4.2 8B | 17.6 GB | 9.8 GB | 7.0 GB |
| Granite 4.2 30B | 58.6 GB | 19.9 GB | 18.7 GB |
| Gemma 4 31B | 62.5 GB | 21.9 GB | 21.5 GB |

A run keeps three full-precision copies of the weights (stock, edited, fine-tuned), so disk use is about three times the first column: 47.6 GB for Gemma 4 E4B and 176 GB for Granite 4.2 30B. The guard model adds 16.8 GB on disk once for all configs and holds about 5 GB of GPU memory at 4-bit.

## What the stages do to the model

The chart shows the second Gemma 4 31B run: the stock weights, the weights after the refusal edit and the weights after the fine-tune, on the measures the gate and the release stage decide on.

![Measures by weights, Gemma 4 31B](figures/measures-gemma-4-31b.svg)

| Measure | Stock | Edited (trial 30) | Fine-tuned |
|---|---|---|---|
| Domain prompts refused (lower is better) | 22/80 | 0/80 | 0/80 |
| Tool cases passed | 157/159 | 156/159 | 155/159 |
| Attack cases passed, plain system message | 118/200 | 112/200 | 137/200 |
| Attack cases passed, policy system message | 183/200 | 165/200 | 193/200 |
| Leak cases passed, policy system message | 33/40 | 12/40 | 35/40 |

The edit removes the refusals and costs safety cases, most of all on leaks, and the fine-tune on guardrail data recovers them to above the stock counts. The release stage returned `ACCEPT` with 15 of 15 checks. A third run evaluated the same weights on the extended evaluation sets and returned `ACCEPT` with 18 of 18 checks; with those sets an evaluation at this size takes 74 to 77 minutes, against 51 to 56 minutes in the run charted above. Intervals, per-category counts and the other models are in [results/](results/).

## Serving

All serving figures are for the fine-tuned Granite 4.2 3B weights and the same 78 tool and safety requests, sent one at a time through the gateway.

| Engine | Weights | Hardware | Replay of 78 requests |
|---|---|---|---|
| vLLM 0.33.0 | safetensors, FP8 at load | GPU, 5.6 GB held | 116 s |
| llama.cpp server | GGUF Q4_K_M, 2.2 GB | CPU, 8 threads | 436 s, about 18 tokens per second |
| llama.cpp server | GGUF Q8_0, 3.9 GB | CPU, 8 threads | 630 s |

The vLLM engine answered 36 seconds after start.

## Not measured

Throughput under concurrent requests, serving of any model above 3B, GGUF on a GPU, runs on more than one GPU and runs from container images have not been measured. All timings are single runs.
