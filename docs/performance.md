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
| Muse Glimmer 1.5 30B | 29.6B | 3 h 41 min | 11 h 35 min | every stage, over three launches; the first two stopped on faults the model exposed, and their failed stages are not counted |

The search ran at batch size 16 for the 8B model and at batch size 8 for the three largest.

## Inkling 2 Mini edit and fine-tune loop

The numbered stages do not load Inkling 2 Mini, and its refusal edit and fine-tunes ran with the scripts in `scripts/inkling2_loop` ([results/inkling-2-mini.md](results/inkling-2-mini.md)). The work used two hosts: the 24 GB GPU of the other figures on this page, for the edit search, the first fine-tune and every evaluation, and one 94 GB H100 GPU under a batch scheduler, for row generation and the three later fine-tunes. The times below are GPU time from the loop's records and the scheduler's job times; the downloads of the weights and the time between runs are not counted.

| Work | GPU | Seconds | Time |
|---|---|---|---|
| Refusal directions measured and 58 edit candidates screened at strengths 2 to 5 | 24 GB | about 18,000 | about 5 h |
| Memory probes and smoke runs of the fine-tune | 24 GB | about 1,000 | under 20 min |
| First fine-tune: 300 steps of 8 rows, 1,024-token limit, 582,123 tokens, 21.0 GB peak | 24 GB | 26,809 | 7 h 27 min |
| Evaluations of six sets of weights whose answers carry reasoning | 24 GB | 51,563 | 14 h 19 min |
| Evaluations of the first fine-tune and its re-edit, whose answers carry none | 24 GB | 6,340 | 1 h 46 min |
| On-policy training and held-out rows | 94 GB | 1,539 | 25 min 39 s |
| Guardrail and disclosure rows, three runs | 94 GB | 1,015 | 16 min 55 s |
| On-policy fine-tune: 250 steps, 4,096-token limit, 2,271,363 tokens, 86.5 GB peak | 94 GB | 8,662 | 2 h 24 min |
| Fine-tune with disclosure rows: 280 steps, 2,319,420 tokens | 94 GB | 9,237 | 2 h 34 min |
| Fine-tune with wide disclosure rows: 300 steps, 2,366,402 tokens | 94 GB | 9,723 | 2 h 42 min |
| Setup, smoke runs and cancelled jobs | 94 GB | 1,096 | 18 min |

The fine-tune times on the 94 GB GPU are the scheduler's job times, which include loading the model and merging the adapter; the training alone took 8,441, 9,018 and 9,501 seconds. An evaluation of one set of weights (text sets and the tool and safety replay) takes 2.2 to 2.6 hours on the 24 GB GPU, and about 53 minutes for weights that write no reasoning, whose answers are shorter. In total the loop used about 29 hours of the 24 GB GPU and 8 hours 41 minutes of the 94 GB GPU. One pass from stock weights to evaluated fine-tuned weights takes about 13 hours: the edit search, row generation, one fine-tune on the 94 GB GPU and one evaluation.

The fine-tune trained about 22 tokens per second on the 24 GB GPU, where each expert is expanded from its published precision on every forward pass and the passes are cut to 1,400 padded tokens, and 250 to 270 tokens per second on the 94 GB GPU, which keeps the experts at 16 bits once expanded and takes passes of 5,120 tokens. The two runs differ in row limit and rows, so the rates compare the hosts and are not a measure of one setting.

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

## Handoff kit

The kit for Gemma 4 E4B is 40.4 GB in 217 files ([handoff-kit.md](handoff-kit.md)). The step times are for one host with the kit, the assembled directory and the run on one local NVMe disk and the files in the page cache. Reading the kit from removable media adds the read time of 40 GB at the speed of that media.

![Kit steps, Gemma 4 E4B](figures/kit-steps-gemma-4-e4b.svg)

| Step | What it does | Time |
|---|---|---|
| Build the image | five environments from the lock files, package cache warm | 3 min 46 s |
| Build the kit | copy, cut files above 4 GB into parts, hash, sign | 1 min 33 s |
| Manifest check | `sha256sum -c` over 215 lines | 33 s |
| Signature check | `openssl dgst -verify` | under 1 s |
| Assemble | join the parts, hash each part and each joined file | 81 s |
| Intake stage from the kit | hash 31 weights and dataset files, check 174 other files, content check, two scanners | 60 s |

The stages were then run from the image with the network blocked and compared with the run from local environments on the same host with a network.

![Time per stage, local environments and the kit image](figures/stage-time-image-gemma-4-e4b.svg)

| Stage | Local environments, seconds | Kit image, network blocked, seconds |
|---|---|---|
| intake | 56 | 60 |
| data | 12 | 20 |
| baseline | 727 | 747 |
| abliterate (search of 40 trials, first export) | 2,552 | 2,606 |
| gate | 716 | 740 |
| finetune (300 steps, merge) | 793 | 828 |
| final | 583 | 627 |
| guard | 1,189 | 1,203 |
| release | 23 | 41 |
| monitor (evaluation rerun) | 562 | 606 |
| All stages | 7,213 | 7,479 |

The stages from the image took 4 percent longer in total. An upload of large files from the same disk ran on the host from the end of the refusal edit search to the end of the run, so the stages from the fine-tune onward carry that load. An earlier rehearsal with no other load on the host took 7,360 seconds, 2 percent longer than the run from local environments ([handoff-kit.md](handoff-kit.md), "Rehearsal"). Peak GPU memory in the fine-tune was 11.72 GB in all three runs.

*Serving from the kit:* vLLM 0.33.0 from the image loaded the released Gemma 4 E4B weights with the network blocked and answered 112 seconds after start, with FP8 conversion at load. Five requests were sent through the gateway by hand: the three tool requests returned in 0.5 to 0.7 seconds each. The replay of 78 requests has not been run for this model.

## Not measured

Throughput under concurrent requests, the serving replay for any model above 3B, GGUF on a GPU, runs on more than one GPU, a kit read from removable media and a kit for a model above 8B have not been measured. All timings are single runs.
