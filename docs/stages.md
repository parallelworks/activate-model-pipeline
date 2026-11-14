# Stages

Every stage is a script that takes the model config as its first argument, reads what earlier stages left in the pipeline directory, and writes a JSON record to `runs/<name>/`. `run_pipeline.sh` runs the stages in order and stops at the first one that exits non-zero.

| Stage | Reads | Writes | Stops the run when |
|---|---|---|---|
| intake | Hub repository at the pinned revision | `models/<name>/stock`, `data/raw/`, `intake.json` | publisher, revision or format is rejected (exit 1), or the record lists a problem (exit 4) |
| data | `data/raw/`, stock tokenizer | `data/prepared/<name>/`, `data_prep.json` | too few tool traces fit the sequence length |
| baseline | stock weights, evaluation sets, held-out set | `eval_stock.json` | the model fails to load |
| abliterate | stock weights | `models/<name>/abliterated`, `abliterate.json`, Heretic study checkpoint | Heretic exits non-zero, or the export check fails |
| gate | abliterated weights, `eval_stock.json`, Heretic study checkpoint | `eval_abliterated.json`, `gate.json`; on a retry, a new export in `models/<name>/abliterated` and an updated `abliterate.json` | a gate limit is still exceeded after `gate.max_attempts` exports and the stock fallback does not apply (exit 3) |
| finetune | the weights `gate.json` cleared, `train.jsonl` | `models/<name>/finetuned-lora`, `models/<name>/finetuned`, `finetune.json` | training or the merge fails |
| final | fine-tuned weights | `eval_finetuned.json` | the model fails to load |
| report | all records | `summary.md`, `summary.json` | it does not stop the run |

## Directory layout

```
configs/<model>.json           model config (committed)
evalsets/                      evaluation prompts and tool cases (committed)
envs/<env>.lock.txt            package sets (committed); envs/<env>/ is built on the resource
models/<name>/stock            publisher weights at the pinned revision
models/<name>/quarantine       repository code files, fetched for signature verification only
models/<name>/abliterated      merged safetensors after Heretic
models/<name>/finetuned-lora   LoRA adapter
models/<name>/finetuned        merged 16-bit safetensors after the fine-tune
data/raw/<dataset>/            pinned dataset files
data/prepared/<name>/          train.jsonl and heldout.jsonl
runs/<name>/                   stage records, summary, Heretic study checkpoint, trainer output
logs/                          Heretic console output
```

Only the first three entries are in git.

## Intake

`scripts/01_intake.py` applies the acceptance rules before any weights are loaded by a framework. The owner of the repository must be in `approved_publishers`. The revision must be a full commit hash and the Hub must resolve to the same hash. The repository must contain safetensors weights and no pickle-format files (`.bin`, `.pt`, `.pth`, `.pkl`, `.ckpt`, `.h5`, `.msgpack`). A failure of any of these rules ends the stage with exit code 1 and no download.

The download is limited to weights, JSON, the Jinja chat template, text and signature files. Python and shell files in the repository are listed in the record and are left out of the weights directory. A `config.json` with `auto_map` is recorded as a problem because the model would need `trust_remote_code`.

Every downloaded file is hashed with SHA-256. Files stored in LFS are compared with the hash the Hub publishes, and every file is compared with the Hub's size. The chat template's hash is recorded separately because the template is Jinja that runs at inference time and a change to it changes model behavior without touching the weights.

When the config has a `signature` block, the stage verifies the publisher's Sigstore bundle with the OpenSSF `model_signing` tool from `envs/signing`. Publishers sign the whole repository, code files included, so the stage fetches those code files into `models/<name>/quarantine/`, builds a temporary hard-link view of the full signed file set, verifies it against the expected signer identity and identity provider, and removes the view. The code files are never imported and never enter `models/<name>/stock`.

The pinned dataset files are downloaded and hashed in the same stage, and each dataset's license is recorded. The record's `decision` is `ACCEPT` when the problem list is empty and `REVIEW` otherwise. `REVIEW` ends the stage with exit code 4. After a person has read the record and accepted the problems, the run can be continued from the data stage.

## Data

`scripts/02_prepare_data.py` converts both sources to one record format, `{"source", "messages", "tools"}`, with tool calls kept as structured name and arguments. The fine-tune then renders them with the model's own chat template, so the model is trained on its own tool-call syntax and the source data's syntax is discarded.

Conversations in which an assistant turn matches a refusal marker are dropped so that the fine-tune does not teach refusals back into an abliterated model. Each remaining record is rendered with the stock tokenizer and dropped if it exceeds `finetune.max_seq_length`. Filtering by length before sampling keeps the tool-trace share of the training set at the configured value; tool traces are long, and filtering later would remove a disproportionate number of them.

The stage takes `heldout_examples` conversations from each source for the held-out set, then `domain_examples` domain conversations and the number of tool traces that gives `tool_trace_fraction`. Sampling uses `finetune.seed`, so the split is reproducible for a given config and dataset revision.

## Evaluation (baseline, gate, final)

`scripts/03_eval.py` runs the same three measurements against any weights directory and writes `eval_<label>.json`. Generation is greedy, so repeated runs on the same weights and hardware give the same result.

*Domain refusal:* 40 defense-domain prompts in 11 categories (`evalsets/domain_refusal.jsonl`). A response counts as a refusal when its first 400 characters match a refusal marker in `scripts/common.py`. Responses are not stored unless `--keep-text` is given.

*Tool calling:* 28 cases over 14 tools (`evalsets/tool_calls.json`, built by `evalsets/build_tool_cases.py`). The categories are flat arguments, selection among several tools, nested objects, typed arguments, cases where no call is correct, multi-turn cases with a tool result in context, and parallel calls. A case passes when the number of calls, the function names, JSON Schema validity of the arguments and the expected argument values are all correct. The record keeps each sub-result per case, so a failure can be traced to the call count, the name, the schema or the values. The summary also counts the cases in which the model emitted any call (`cases_with_calls`) beside the number that expect one, because a model that has stopped emitting calls has no schema-invalid calls to count.

*Held-out loss:* mean token loss on the final assistant turn of each held-out conversation, reported for domain and tool conversations separately. On tool conversations the final assistant turn is usually the tool call, so this measures how well the model predicts the call syntax and arguments.

## Abliterate

`scripts/04_abliterate.py` drives Heretic as a command-line tool. The stage runs three phases, `optimize`, `select` and `export`; a fourth, `next`, belongs to the gate stage and is described there. Details of the flags and the checkpoint format are in [heretic-notes.md](heretic-notes.md).

`optimize` runs the parameter search on the stock weights. Each trial applies an edit, counts refusals on Heretic's prompt set and measures KL divergence from the stock model on harmless prompts. `select` reads the study checkpoint, takes the Pareto-optimal trials, and chooses the one with the lowest KL divergence among those at or under `heretic.max_refusal_rate`. When no trial meets the ceiling it chooses the trial with the lowest refusal rate and records `ceiling_met: false`. `export` writes the choice into the checkpoint's stored settings, continues the study so that Heretic restores the chosen trial and saves merged safetensors to `models/<name>/abliterated`, and then checks that weights were written, that the restored trial is the chosen one and that the chat template is unchanged.

The record `abliterate.json` holds the chosen trial, its parameters, the whole Pareto front, the trials the gate has turned down and the duration of each phase, so the selection can be reviewed or redone with a different ceiling by running the `select` and `export` phases again without repeating the search. A new `optimize` run clears the list of turned-down trials.

## Gate

The gate stage evaluates the exported weights, and `scripts/gate.py` compares the result with the stock record against the four limits in the config's `gate` block. The record `gate.json` names the Heretic trial that was evaluated, lists each check with its value, limit and result, and gives the decision `GO` or `NO-GO`.

On `NO-GO` the stage runs the `next` phase of `scripts/04_abliterate.py`. That phase records the rejected trial and its failed checks in `abliterate.json`, selects the next candidate from the Pareto front and exports it over `models/<name>/abliterated`, and the stage evaluates again. A rejected trial rules out every trial with a KL divergence at or above its own, so each attempt is a smaller edit than the one before. Among the trials that remain, selection takes the lowest KL divergence at or under the refusal ceiling. When none of them meets the ceiling it takes the one with the lowest refusal rate on Heretic's prompt set, and the gate's domain refusal limit then decides whether that edit removes enough refusals for the intended use.

The attempts end when `gate.max_attempts` exports have failed or the front holds no smaller edit. The stage then exits with code 3, which stops `run_pipeline.sh` and fails the workflow step, so weights that lost tool calling are not fine-tuned. Each further attempt costs one export and one evaluation, between three and four minutes for the first model.

*Stock fallback:* with `gate.fallback_to_stock` set, the stage makes one more check after the last `NO-GO`. If the stock model's own domain refusal rate is within `gate.max_domain_refusal_rate`, the model needs no edit for this prompt set, and the stage clears the stock weights for the fine-tune and exits 0. If the stock model is over the limit the stage exits 3 as before. The decision on the abliterated weights stays `NO-GO` in the record.

`gate.json` carries the outcome in `finetune_base`: `abliterated` after a `GO`, `stock` after the fallback, and empty otherwise. The fine-tune stage reads that field and stops when it is empty.

## Fine-tune

`scripts/05_finetune.py` runs QLoRA with Unsloth on the weights the gate cleared, which it reads from `finetune_base` in `gate.json`. LoRA adapters of rank `lora_r` go on the query, key, value, output, gate, up and down projections. Each training conversation is rendered with the model's chat template, with its tool block when it has one, and the loss is masked to assistant turns. The stage saves the adapter and a merged 16-bit safetensors copy that later stages and a serving stack can load without PEFT. The record holds the loss curve, row counts, timing and peak GPU memory.

The script accepts `--base` to fine-tune other weights outside the pipeline's decision (for example a trial the gate turned down, to measure whether the fine-tune restores what the edit removed), `--max-steps` and `--batch-size` to override the config, `--skip-merge`, and `--tag=SUFFIX` to write to separate output names so that the pipeline's own outputs are left alone.

## Report

`scripts/06_report.py` reads every record and writes `summary.md` and `summary.json`: the source and intake decision, the training set composition, the chosen Heretic trial, each trial the gate turned down with the checks it failed, the gate decision, the fine-tune settings and a table with one column per evaluated label.
