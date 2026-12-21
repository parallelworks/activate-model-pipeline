# Open weight model pipeline (prototype)

This repository holds a prototype pipeline for preparing an open weight model for agentic tool calling inside a controlled boundary. It takes publisher weights through intake, measures the stock model, abliterates with Heretic, checks that tool calling survived, fine-tunes with Unsloth on domain, tool and guardrail data, measures again, measures a guard model as a screen on tool output, decides whether the result meets fixed limits, signs the accepted weights with their evidence, and runs the monitoring check a deployment repeats afterwards. One JSON config per model drives every stage, and every stage writes a JSON record under `runs/<model>/`.

![The stages of the pipeline, their decisions and what a release produces](docs/figures/pipeline.svg)

Seven models from 3.7B to 31.4B parameters have been taken through the pipeline so far: Granite 4.2 3B, 8B and 30B, Gemma 4 E4B and 31B, Inkling 2 Mini and Muse Glimmer 1.5 30B. Each ran on one 24 GB GPU, and Inkling 2 Mini also on one 94 GB GPU. [docs/results/](docs/results/README.md) has a summary table and one page per model with the measures, decisions and timing of each run. The stages are model-agnostic apart from the config; [docs/adding-a-model.md](docs/adding-a-model.md) lists what a new model needs.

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

Stage times, memory, disk and serving figures for every model are in [docs/performance.md](docs/performance.md). On the 24 GB GPU a whole run takes from under 2 hours for a model of 3B to 8B parameters to 7 to 12 hours for one of about 30B, most of it in the refusal edit search and the evaluations.

## Documentation

| Document | Contents |
|---|---|
| [docs/stages.md](docs/stages.md) | What each stage does, what it reads, writes and stops on, and the directory layout. |
| [docs/environments.md](docs/environments.md) | The Python environments, why there are several, and how a site without internet access builds them. |
| [docs/security-process.md](docs/security-process.md) | The security process behind the stages: written policy, guardrail training data, tool-call monitor, output filter, guard model screen, safety and memorization evaluation, release decision, signed evidence and monitoring check, with each step marked implemented or planned. |
| [docs/config.md](docs/config.md) | Every key in a model config, and the keys of a served-only config. |
| [docs/serving.md](docs/serving.md) | The serving gateway: deployment file, what happens to a request, the hold and approval flow, limits, the replay through a served endpoint, a model evaluated behind an engine only, the serve check and starting a deployment. |
| [docs/activate-workflow.md](docs/activate-workflow.md) | Workflow jobs, inputs and run options, launch and registration commands, the dashboard workflow and its session, and resource requirements. |
| [docs/dashboard.md](docs/dashboard.md) | The run dashboard: the choice of run, the stage timeline, the Heretic search chart, the fine-tune loss chart, the measures and the decisions, and the files it reads. |
| [docs/testing.md](docs/testing.md) | Unit tests, stage smoke runs and the end to end test. |
| [docs/adding-a-model.md](docs/adding-a-model.md) | Steps for a new model config. |
| [docs/heretic-notes.md](docs/heretic-notes.md) | Heretic flags, checkpoint handling and observed behavior. |
| [docs/results/](docs/results/README.md) | Recorded results: a summary table across models and one page per model. |
| [docs/handoff-kit.md](docs/handoff-kit.md) | The handoff kit for a boundary with no network: contents and sizes, building a kit, the transfer design, receiving a kit, what is checked and when, the rehearsal with the network blocked, host needs, and the state of each piece. |
| [docs/performance.md](docs/performance.md) | Time by model and by stage, memory and disk, the effect of each stage on the measures, and serving figures, with a chart and a table for each. |
| [docs/figures/](docs/figures/) | Sources of the diagrams and charts, and the script that rebuilds them. |
| [docs/known-limits.md](docs/known-limits.md) | Limits of the evaluation sets, the search, the signing setup, the controls outside the model and the intake checks. |
| [docs/go-handoff.md](docs/go-handoff.md) | Plan for packaging the pipeline as a Go binary, with the practices taken from the ACTIVATE Studio port. |
| [schemas/README.md](schemas/README.md) | Source and hashes of the CycloneDX schema files the release stage validates against. |

## Tests

```
envs/heretic/bin/python -I -m unittest discover -s tests
```

The unit tests need no GPU and no network. The end to end test is a workflow run from a fresh clone. Both are described in [docs/testing.md](docs/testing.md).

