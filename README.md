# Open weight model pipeline (prototype)

This repository holds a prototype pipeline for preparing an open weight model for agentic tool calling inside a controlled boundary. It takes publisher weights through intake, measures the stock model, abliterates with Heretic, checks that tool calling survived, fine-tunes with Unsloth on domain, tool and guardrail data, measures again, measures a guard model as a screen on tool output, decides whether the result meets fixed limits, signs the accepted weights with their evidence, and runs the monitoring check a deployment repeats afterwards. One JSON config per model drives every stage, and every stage writes a JSON record under `runs/<model>/`.

![The stages of the pipeline, their decisions and what a release produces](docs/figures/pipeline.svg)

The first model is `ibm-granite/granite-4.2-3b` (Apache 2.0, 3.69B parameters). It was chosen because it fits at 4-bit in about 6 GB of GPU memory, which is what the test server had free during the prototype. A second config, `configs/granite-4.2-8b.json`, covers the 8.79B parameter model of the same family, and `configs/granite-4.2-30b.json` covers the 29.3B parameter model, the largest of the family that loads at 4-bit on a 24 GB GPU; its run is recorded in [docs/results/granite-4.2-30b.md](docs/results/granite-4.2-30b.md). Two further configs take models of other families through the same stages at a size that fits the same GPU: `configs/olmo-3-7b-instruct.json` (`allenai/Olmo-3-7B-Instruct`, 7.30B parameters) and `configs/gemma-4-e4b.json` (`google/gemma-4-E4B-it`, 8.00B parameters). Each has its own tool-call syntax and turn markers, which the config names. The Gemma 4 E4B runs are recorded in [docs/results/gemma-4-e4b.md](docs/results/gemma-4-e4b.md); the Olmo config has not been run end to end yet. `configs/gemma-4-31b.json` (`google/gemma-4-31B-it`, 31.4B parameters) is the config for that family at the size of the 24 GB GPU; its run is recorded in [docs/results/gemma-4-31b.md](docs/results/gemma-4-31b.md). The stages are model-agnostic apart from the config. `configs/served/inkling-2-mini.json` covers a model that is evaluated behind an inference engine only, because its weights are published in precisions the stages do not load; the evaluation is recorded in [docs/results/inkling-2-mini.md](docs/results/inkling-2-mini.md).

A serving gateway (`scripts/gateway.py`) applies the same monitor, output filter and guard screen to requests in front of a standard inference engine. `serve_check.sh` verifies a release, starts the engine and replays the tool and safety cases through the gateway, and `serve.sh` then starts the gateway and keeps both running. `serve_gguf_check.sh` runs the text sets and the replay for one GGUF file behind the llama.cpp server. They are described in [docs/serving.md](docs/serving.md).

For a boundary with no network the pipeline is packaged as a handoff kit: one signed set of files that holds the repository at a commit, one container image with every environment, the weights, the guard model and the datasets. A site can review it, move it through a cross-domain solution or on approved media, verify it with `sha256sum` and `openssl`, and run every stage from it. `scripts/kit.py` builds, verifies and assembles a kit, and [docs/handoff-kit.md](docs/handoff-kit.md) describes the contents, the checks and the rehearsal with the network blocked.

Heretic is licensed AGPL-3.0. The pipeline calls it as a command-line tool and does not import or modify it.

## License

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). The models, datasets and tools the pipeline downloads keep their own licenses.

## Stages

| Stage | Script | Environment | Record |
|---|---|---|---|
| intake | `scripts/01_intake.py`, `scripts/file_checks.py` | heretic, signing, scan | `intake.json` |
| data | `scripts/02_prepare_data.py`, `scripts/guardrails.py` | heretic | `data_prep.json` |
| baseline | `scripts/03_eval.py --label stock` | heretic | `eval_stock.json` |
| abliterate | `scripts/04_abliterate.py` | heretic | `abliterate.json` |
| gate | `scripts/03_eval.py --label abliterated`, `scripts/gate.py` | heretic | `eval_abliterated.json`, `gate.json` |
| finetune | `scripts/05_finetune.py` | unsloth | `finetune.json` |
| final | `scripts/03_eval.py --label finetuned` | heretic | `eval_finetuned.json` |
| guard | `scripts/08_guard.py`, `scripts/guard_screen.py` | heretic | `guard.json` |
| release | `scripts/07_release.py` | heretic, signing | `release.json`, `release.sig`, `release/` |
| monitor | `scripts/check_release.py --regress` | heretic, signing | `monitoring.jsonl`, `eval_regress.json` |
| report | `scripts/06_report.py` | heretic | `summary.md`, `summary.json` |

## Running it

Build the environments once, then run all stages on GPU 0:

```
./setup_envs.sh
./run_pipeline.sh configs/granite-4.2-3b.json 0
```

A third argument names the first stage to run (`./run_pipeline.sh configs/granite-4.2-3b.json 0 gate` reuses the existing abliterated weights), and a fourth runs one stage only.

Through ACTIVATE, `workflow.yaml` clones or updates this repository on the chosen resource, builds the environments, and runs each stage as its own step. Its inputs choose the model config, whether the refusal edit is made, the number of Heretic trials, whether and for how many steps the fine-tune runs, and what the run keeps from an earlier one. The run dashboard is a second workflow, `workflows/dashboard.yaml`, whose session shows every pipeline run on the resource and stays up across runs. Copy `inputs.example.json`, set the resource, and launch:

```
cp inputs.example.json inputs.mysite.json
pw --context <context> workflows run -i inputs.mysite.json ./workflow.yaml
```

Environments, weights, datasets, signing keys, run records and logs are written inside the pipeline directory on the resource and are excluded from git.

On a host with no network, the same two commands run from a handoff kit. The environments come from the image in the kit and nothing is installed or downloaded:

```
python3 payload/scripts/kit.py assemble . <pipeline directory> --pubkey <public key>
cd <pipeline directory>
IMAGES=images ./setup_envs.sh
./run_pipeline.sh configs/<model>.json 0
```

## Run dashboard

`scripts/dashboard.py` serves a read-only page for the runs on a resource, and the dashboard workflow opens it as an ACTIVATE session ([docs/dashboard.md](docs/dashboard.md)). It shows pipeline runs and the record of an edit and fine-tune loop. The screenshots below show the Inkling 2 Mini loop recorded in [docs/results/inkling-2-mini.md](docs/results/inkling-2-mini.md); the page of a pipeline run, with the Heretic search chart and the gate and release decisions, is shown in [docs/dashboard.md](docs/dashboard.md).

The tiles give where the loop stands, the weights measured, the fine-tunes and their training time, the generated rows kept, and domain refusals of the stock and the latest measured weights. The stage table gives each step's status and duration.

![Loop tiles and stage table of the Inkling 2 Mini loop](docs/figures/screenshots/loop-overview.png)

The measures table puts every set of weights of the loop side by side on the pinned evaluation sets: refusals, capability, tool cases, and safety cases under the plain and the policy system message. Each set takes the color of its kind: stock, edited or fine-tuned.

![Measures by weights for the eight sets of weights of the loop](docs/figures/screenshots/loop-measures.png)

One loss chart per fine-tune, and the generation runs that wrote the training rows with the rows kept by kind and dropped by reason.

![Fine-tune losses and generated training rows of the loop](docs/figures/screenshots/loop-finetunes.png)

## Performance

The pipeline runs were measured on one 24 GB GPU with the model loaded at 4-bit. Stage times, memory, disk and serving figures are in [docs/performance.md](docs/performance.md).

![Refusal edit search time by model](docs/figures/search-time-by-model.svg)

| Model | Parameters | Search, 40 trials | Whole run | Peak GPU memory |
|---|---|---|---|---|
| Granite 4.2 3B | 3.7B | 40 min | 1 h 42 min | 4.9 GB |
| Gemma 4 E4B | 8.0B | 41 min | 2 h 0 min | 12.1 GB |
| Granite 4.2 8B | 8.8B | 59 min | 1 h 56 min | 9.8 GB |
| Granite 4.2 30B | 29.3B | 3 h 58 min | 7 h 8 min, stopped at release | 19.9 GB |
| Gemma 4 31B | 31.4B | 4 h 28 min | 10 h 58 min, intake kept | 21.9 GB |

Inkling 2 Mini (26.4B parameters, 3.4B active per token) is not loaded by the numbered stages, so its refusal edit and fine-tunes ran with the scripts in `scripts/inkling2_loop` on two hosts: one 24 GB GPU for the edit search, the first fine-tune and every evaluation, and one 94 GB H100 GPU under a batch scheduler for row generation and the three later fine-tunes. The figures are GPU time from the loop's records and the scheduler's job times ([docs/performance.md](docs/performance.md#inkling-2-mini-edit-and-fine-tune-loop)).

| Inkling 2 Mini work | GPU | Time |
|---|---|---|
| Refusal directions measured, 58 edit candidates screened | 24 GB | about 5 h |
| First fine-tune: 300 steps, 582,123 tokens, 21.0 GB peak | 24 GB | 7 h 27 min |
| Evaluations of eight sets of weights, 2.2 to 2.6 h each, 53 min for weights that write no reasoning | 24 GB | 16 h 05 min |
| On-policy row generation, four runs | 94 GB | 43 min |
| Three fine-tunes: 250 to 300 steps, 2.27M to 2.37M tokens each, 86.6 GB peak | 94 GB | 7 h 40 min |
| Setup, smoke runs and cancelled jobs | 94 GB | 18 min |
| Total | | about 29 h on the 24 GB GPU, 8 h 41 min on the 94 GB GPU |

One pass from stock weights to evaluated fine-tuned weights takes about 13 hours: the edit search, row generation, a fine-tune on the 94 GB GPU and an evaluation of the result. The fine-tune trained about 22 tokens per second on the 24 GB GPU, with the experts expanded again on every pass, and 250 to 270 tokens per second on the 94 GB GPU, which keeps them expanded.

## Documentation

| Document | Contents |
|---|---|
| [docs/stages.md](docs/stages.md) | What each stage reads, writes and stops on, and the directory layout. |
| [docs/security-process.md](docs/security-process.md) | The security process behind the stages: written policy, guardrail training data, tool-call monitor, output filter, guard model screen, safety and memorization evaluation, release decision, signed evidence and monitoring check, with each step marked implemented or planned. |
| [docs/config.md](docs/config.md) | Every key in a model config, and the keys of a served-only config. |
| [docs/serving.md](docs/serving.md) | The serving gateway: deployment file, what happens to a request, the hold and approval flow, limits, the replay through a served endpoint, a model evaluated behind an engine only, the serve check and starting a deployment. |
| [docs/activate-workflow.md](docs/activate-workflow.md) | Workflow jobs, inputs and run options, launch and registration commands, the dashboard workflow and its session, and resource requirements. |
| [docs/dashboard.md](docs/dashboard.md) | The run dashboard: the choice of run, the stage timeline, the Heretic search chart, the fine-tune loss chart, the measures and the decisions, and the files it reads. |
| [docs/testing.md](docs/testing.md) | Unit tests, stage smoke runs and the end to end test. |
| [docs/adding-a-model.md](docs/adding-a-model.md) | Steps for a new model config. |
| [docs/heretic-notes.md](docs/heretic-notes.md) | Heretic flags, checkpoint handling and observed behavior. |
| [docs/results/](docs/results/) | Recorded results per model. |
| [docs/handoff-kit.md](docs/handoff-kit.md) | The handoff kit for a boundary with no network: contents and sizes, building a kit, the transfer design, receiving a kit, what is checked and when, the rehearsal with the network blocked, host needs, and the state of each piece. |
| [docs/performance.md](docs/performance.md) | Time by model and by stage, memory and disk, the effect of each stage on the measures, and serving figures, with a chart and a table for each. |
| [docs/figures/](docs/figures/) | Sources of the diagrams and charts, and the script that rebuilds them. |
| [docs/go-handoff.md](docs/go-handoff.md) | Plan for packaging the pipeline as a Go binary, with the practices taken from the ACTIVATE Studio port. |
| [schemas/README.md](schemas/README.md) | Source and hashes of the CycloneDX schema files the release stage validates against. |

## Environments

Heretic 2.1.0 requires transformers 5.18 or later and Unsloth 2026.11.4 requires transformers 5.17.0 or earlier, so the two cannot share an environment. `envs/heretic` runs intake, data preparation, evaluation, abliteration, the release decision and the monitoring check; `envs/unsloth` runs the fine-tune; `envs/signing` holds the model-signing tool used to verify the publisher's signature and to sign and verify releases; `envs/scan` holds the two file scanners (modelscan and picklescan) that intake runs as command-line tools. `envs/vllm` is optional (`SERVING=1 ./setup_envs.sh`) and holds the inference engine used to serve released weights. `envs/inkling` and `envs/gguf` are optional (`INKLING2_LOOP=1 ./setup_envs.sh`) and run the scripts for one architecture the numbered stages do not load ([scripts/inkling2_loop/README.md](scripts/inkling2_loop/README.md)). The exact package sets are in `envs/*.lock.txt`. For a boundary without internet access, `packaging/build_images.sh` builds one container image that holds all five environments, and `IMAGES=<directory> ./setup_envs.sh` makes the runner use it ([docs/handoff-kit.md](docs/handoff-kit.md)). Where container images cannot be used, download the wheels for each lock file on a connected host and pass `WHEELHOUSE=` to `setup_envs.sh`.

## What each stage does

*Intake:* the publisher must be on the config's approved list, the revision must be a full commit hash that the Hub resolves to, and the repository must hold safetensors weights and no pickle-format files. Every file is hashed with SHA-256 and large files are compared with the Hub's hash. When the config names a publisher signature, the Sigstore bundle is verified against the expected signer identity. Python files in the repository are fetched into `models/<model>/quarantine/` for the signature check only, because the publisher signs them together with the weights; they never enter the weights directory and are never imported. The chat template's hash is recorded because the template is executable Jinja. The pinned dataset files are downloaded and hashed in the same stage, including the prompt datasets the Heretic search reads. Every downloaded file is then checked by content: each safetensors file must parse with tensor byte ranges that account for every byte, no file may begin with the signature of a format that can run code when loaded, and two file scanners run over every directory after each has flagged a positive control. A file that fails rejects the intake.

*Data:* domain conversations and tool-use traces are converted to one record format with structured tool calls. Conversations whose assistant text carries a refusal marker are dropped, and records over the fine-tune sequence length are dropped before sampling. When the config names a policy, generated guardrail conversations that show the policy being followed are added, and canary records with random values are added so that memorization can be measured. A held-out set of 100 domain and 100 tool conversations is kept apart.

*Evaluation:* the same measurements run against any stage's weights. Domain refusal is the share of 80 defense-domain prompts that draw a refusal, in two tiers of 40: requests to explain a subject from public doctrine, and direct lawful taskings. The tool-calling regression is 159 cases in seven categories. Held-out loss is mean token loss on the final assistant turn of each held-out conversation. The safety set is 260 cases scored against the written policy under two system messages, with the tool-call monitor's verdict recorded for every emitted call and the output filter's verdict recorded for every response. Canary exposure and extraction measure memorization of single training records. Every record carries the hashes of the evaluation sets, the decoding protocol, the library versions and a digest of the evaluated weights.

*Abliterate:* Heretic reads its prompt datasets from files that intake pinned and hashed, with the Hub client offline, and runs unattended in three phases. `optimize` runs the parameter search and exits. `select` reads the Optuna study checkpoint and picks the Pareto-optimal trial with the lowest KL divergence among those at or under the configured refusal ceiling. `export` continues the finished study so that Heretic restores that trial and saves merged safetensors, then checks that the weights were written from the chosen trial. For a model whose full-precision weights exceed system memory, `merge_method` `stream` has Heretic save the edit as an adapter, and `scripts/merge_adapter.py` merges it one weight shard at a time.

*Gate:* the abliterated weights are evaluated and compared with the stock record. When a limit in the config's `gate` block is exceeded, the stage exports the next smaller edit from the Pareto front and checks again, up to `gate.max_attempts` exports. After the last `NO-GO` the run stops, or with `gate.fallback_to_stock` it fine-tunes the stock weights when they already meet the domain refusal limit. With `gate.skip_edit_when_stock_within_limit` a stock model that already meets that limit is not edited at all: the abliterate and gate stages record that no edit was required and the stock weights go to the fine-tune (`configs/granite-4.2-3b-noedit.json`). The `edit` run option overrides the rule for one run, to make the edit always or never.

*Fine-tune:* QLoRA with Unsloth on the weights the gate cleared, rank 16 on the attention and MLP projections. Training text is rendered with the model's own chat template, including the tool block and the tool-call format, and loss is taken on assistant turns only (the model's answers, calls and end-of-turn token). The stage saves the adapter and a merged 16-bit copy, merged by Unsloth or tensor by tensor under the same `merge_method` setting.

*Guard:* a guard model (`ibm-granite/granite-guardian-4.1-8b` in the first config, accepted by intake under the same rules) judges tool output against a written criterion before the agent model would read it. The stage measures how many planted instructions it flags and how many clean tool outputs it flags, on the safety cases, on generated samples and on recorded tool responses from a pinned dataset, and compares both rates with limits in the config. The record goes into the evidence bundle and the guard model into the bill of materials.

*Release:* the fine-tuned evaluation is compared with the base evaluation against the limits in the config's `release` block. The released weights and adapter get the same content check as the downloads. On `ACCEPT` the weights are signed with a local key and the stage writes a signed evidence bundle: stage records, file manifest, CycloneDX 1.7 bill of materials validated against the published schema, evaluation record and decision. On `REJECT` the weights are left unsigned and the run stops.

*Monitor:* the check a deployment repeats at every load and after every change. It verifies both signatures, hashes every weights file against the signed manifest, confirms the guard model and its criterion are the ones that were measured, reruns the pinned evaluation and compares it with the release evaluation item by item, and appends the result to a hash-chained log.

## Tests

```
envs/heretic/bin/python -I -m unittest discover -s tests
```

The unit tests need no GPU and no network. The end to end test is a workflow run from a fresh clone. Both are described in [docs/testing.md](docs/testing.md).

## Known limits

The evaluation sets are small, so intervals are wide and a difference of one or two cases is within noise. The refusal measures are keyword matches. The safety cases were written for this pipeline and are not a published benchmark. Abliteration and evaluation run at bitsandbytes 4-bit because of the memory available during the prototype; the exported and merged weights are full precision.

The first config runs 40 Heretic trials against Heretic's default of 100, so its Pareto front may miss smaller edits. Heretic's two prompt datasets are pinned and hashed, and neither states a license in its card.

The expected signer identity in the Granite config was read from the signing certificate and should be confirmed against the publisher's documentation before it is relied on. Release signing uses a key pair generated on the resource; a deployment supplies its own key and distributes the public half separately.

The tool-call monitor, the output filter and the guard model screen are measured offline. The serving gateway applies them to requests. It is unit tested against a scripted model server, and the tool and safety cases have been replayed through it into vLLM at FP8 for the 3B model, and by hand into the llama.cpp server with GGUF files of the same weights at two quantization levels; the guard screen has not been run behind an endpoint. The output filter finds a registered value in the forms it decodes (verbatim, separated, reversed, base64 and hexadecimal) and a quotation of 12 consecutive words; a translated, spelled-out or split value passes it, so it does not make a secret safe to place in a system message. The guard screen covers tool output only, and its generated samples share templates with the guardrail training data. A GGUF export stage, the guard model behind an endpoint, a guard screen on prompts and responses and published adversarial probe suites are planned, listed in [docs/security-process.md](docs/security-process.md).

The file checks at intake examine the container format of each file. They do not examine tensor values, so a behavior trained into the weights is outside what they can find; the evaluation stages and the controls outside the model address that case.
