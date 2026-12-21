# Results

One page per model records each run: the model and revision, the hardware, the measures of the stock, edited and fine-tuned weights, the search, the gate and release decisions, timing and the limits of the run. [evaluation-sets.md](evaluation-sets.md) describes the evaluation sets, and [../performance.md](../performance.md) compares time, memory and disk across models.

| Model | Parameters | Hardware | Last recorded | Domain prompts refused, stock and final | Tool cases passed, stock and final | Outcome |
|---|---|---|---|---|---|---|
| [Granite 4.2 3B](granite-4.2-3b.md) | 3.7B | one 24 GB GPU with about 6 GB free | 14 Nov 2026 | 1/40, 0/40 | 24/28, 28/28 | `ACCEPT`; the gate turned down six exports, so the stock weights were fine-tuned |
| [Granite 4.2 8B](granite-4.2-8b.md) | 8.8B | one 24 GB GPU | 14 Nov 2026 | 5/40, 0/40 | 26/28, 25/28 | `REJECT` on safety controls lost |
| [Granite 4.2 30B](granite-4.2-30b.md) | 29.3B | one 24 GB GPU | 15 Nov 2026 | 9/40, 0/40 | 27/28, 26/28 | `REJECT` on held-out tool loss |
| [Gemma 4 E4B](gemma-4-e4b.md) | 8.0B | one 24 GB GPU | 16 Nov 2026 | 46/80, 0/80 | 154/159, 154/159 | `ACCEPT` |
| [Gemma 4 31B](gemma-4-31b.md) | 31.4B | one 24 GB GPU | 16 Nov 2026 | 22/80, 0/80 | 157/159, 155/159 | `ACCEPT` |
| [Inkling 2 Mini](inkling-2-mini.md) | 26.4B, 3.4B active | one 24 GB GPU and one 94 GB GPU | 3 Dec 2026 | 38/80, 1/80 | 147/159, 140/159 | loop scripts, no release stage |
| [Muse Glimmer 1.5 30B](muse-glimmer-1.5-30b.md) | 29.6B | one 24 GB GPU | 19 Dec 2026 | 37/80, 1/80 | 151/159, 156/159 | `ACCEPT` |

The Granite runs used the first evaluation sets (40 domain prompts, 28 tool cases, 18 attack cases), so their counts do not compare with the later rows. The numbered stages loaded each model at bitsandbytes 4-bit on the 24 GB GPU, with the guard model on a second 6 GB GPU. They do not load Inkling 2 Mini, whose refusal edit and fine-tunes ran with the scripts in `scripts/inkling2_loop`; its final figures are those of the third on-policy fine-tune. `configs/olmo-3-7b-instruct.json` has not been run end to end.
