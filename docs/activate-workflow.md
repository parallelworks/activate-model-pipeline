# Running through ACTIVATE

`workflow.yaml` runs the pipeline on a GPU resource as one workflow run with one step per stage. Each step's output and duration appear in the run record, and the stage records stay in the pipeline directory on the resource. The run opens no session and ends when its last stage ends. The run dashboard is a second workflow, `workflows/dashboard.yaml`, started once per resource; its session shows every pipeline run on that resource ([The dashboard workflow](#the-dashboard-workflow)).

## Jobs

| Job | Runs | Steps |
|---|---|---|
| `prepare` | First, on the resource | Clones `repository` at `repository_branch` into `pipeline_dir`, or fast-forwards an existing clone, and prints the commit. Prints GPU memory, runs `setup_envs.sh` (a no-op when the environments exist), and prints the Heretic, Unsloth, model-signing, file scanner and OpenSSL versions. Marks the start of the run in `runs/<name>/stages.jsonl`. |
| `pipeline` | After `prepare`, on the resource | One step per stage, Intake through Report, each calling `run_pipeline.sh <config> <gpu_ids> <start_stage> <stage>`. A stage before `start_stage` prints that it was skipped, and so does a stage a run option turns off. A stage whose output the `reuse` input keeps prints that it was kept. |
| `finish` | After `pipeline`, whatever its outcome | Marks the end of the run in `runs/<name>/stages.jsonl`. |

A failed stage step fails the `pipeline` job and the later stage steps do not start. The gate step retries with smaller edits up to `gate.max_attempts` exports. When the last one is still `NO-GO` the step fails, unless the config sets `gate.fallback_to_stock` and the stock model already meets the domain refusal limit. With `gate.skip_edit_when_stock_within_limit` and a stock model within that limit, the abliterate and gate steps finish in seconds and record that no edit was required. The guard step fails only when the guard model cannot be loaded or run; a guard that misses its limits is recorded and reported, and the run continues. The release step fails when the fine-tuned weights miss a limit in the config's `release` block or a signature check fails, and the weights are then left unsigned. The monitoring step fails when a signature, a hash or the regression rerun does not match the release.

## Inputs

| Input | Default | Meaning |
|---|---|---|
| `resource` | none | Cluster to run on, as a `pw://<user>/<cluster>` URI. Steps run on its login or head node over SSH. |
| `repository` | this repository's SSH URL | Repository to clone. |
| `repository_branch` | `main` | Branch to clone or update. |
| `pipeline_dir` | `~/activate-model-pipeline` | Directory on the resource for the clone, environments, weights, data and records. |
| `config` | `configs/granite-4.2-3b.json` | Model config, relative to the pipeline directory. The input is a dropdown with one entry per file in `configs/`. |
| `edit` | `auto` | Whether the refusal edit is made. `auto` follows the config's `gate` block, `always` runs the Heretic search whatever the stock model scores, and `never` sends the stock weights to the fine-tune unedited. |
| `heretic_trials` | `0` | Trials of the Heretic search. `0` keeps the config's `heretic.n_trials`. The number of startup trials is scaled by the same ratio. |
| `finetune` | `on` | `off` ends the run after the gate: the fine-tune, final evaluation, guard, release and monitoring stages are skipped and the report is written. |
| `finetune_steps` | `0` | Optimizer steps of the fine-tune. `0` keeps the config's `finetune.max_steps`. |
| `heldback_refusal` | empty | Path on the resource of a held-back domain prompt file kept outside the repository. The baseline and final evaluations score it and the release stage applies its limit. Empty keeps the config's `eval.heldback_refusal`, which is normally unset. |
| `reuse` | `none` | Output of an earlier run in the same pipeline directory that this run keeps. `edit` keeps the exported refusal edit, so the Heretic search is not repeated. `weights` keeps the edit and the fine-tuned weights, so neither the search nor the fine-tune is repeated. The stages between them still run ([Restarting part of a run](#restarting-part-of-a-run)). |
| `gpu_ids` | `0` | `CUDA_VISIBLE_DEVICES` for every stage except the guard model screen. |
| `guard_gpu_id` | `0` | `CUDA_VISIBLE_DEVICES` for the guard model screen. A second GPU can be named here when the first has too little free memory for the guard model. |
| `start_stage` | `intake` | First stage to run. Earlier stages are skipped and their outputs reused. |

The six run options reach the stages as the environment variables `PIPELINE_EDIT`, `PIPELINE_HERETIC_TRIALS`, `PIPELINE_FINETUNE`, `PIPELINE_FINETUNE_STEPS`, `PIPELINE_HELDBACK_REFUSAL` and `PIPELINE_REUSE`. `scripts/run_options.py` applies them to the model config and writes the result to `runs/<name>/run_config.json`, which the stages read and which stays in the run directory as the record of what the run was asked to do. The model config in `configs/` is not changed. A value outside the accepted ones stops the step before any stage starts. The release stage copies the options in effect into the signed decision record and the report names them, so a release made with a shortened search or fine-tune says so.

## Launching

Copy `inputs.example.json` to a site file, set `resource`, and run the workflow from a checkout of this repository. Site input files (`inputs.*.json`) are ignored by git.

```
cp inputs.example.json inputs.mysite.json
pw --context <context> workflows run -i inputs.mysite.json ./workflow.yaml
pw --context <context> workflows runs list
pw --context <context> workflows runs logs <run>
```

The workflow runs the stage code from the branch on GitHub, so push changes before launching. The local `workflow.yaml` is the one submitted.

## Registering the workflow

The workflow can be saved on the platform, where it appears in the workflow list with a form for the inputs:

```
pw --context <context> workflows create --yaml workflow.yaml \
  --display-name "Open Weight Model Pipeline" \
  --description "Intake, Heretic refusal edit, Unsloth fine-tune, evaluation and signed release" \
  open-weight-model-pipeline
pw --context <context> workflows run -i inputs.mysite.json open-weight-model-pipeline
pw --context <context> workflows update --yaml workflow.yaml open-weight-model-pipeline
```

A saved workflow runs the YAML stored with it, so update the record after any change to `workflow.yaml`. A workflow record belongs to the user who created it. The stage code still comes from the repository branch at launch.

## The dashboard workflow

`workflows/dashboard.yaml` owns the dashboard server and the session that tunnels to it. Its run is separate from every pipeline run: a pipeline run can start, end, fail or be cancelled without touching the dashboard, and the dashboard can be stopped or restarted during a pipeline run without touching the stages. Start it once on a resource, before or after the first pipeline run.

| Job | Runs | Steps |
|---|---|---|
| `prepare` | First, on the resource | Clones `repository` at `repository_branch` into `dashboard_dir`, or fast-forwards an existing clone, and checks that the built page is in it. Picks a free port. |
| `dashboard` | After `prepare`, on the resource | Serves `scripts/dashboard.py --runs-root <directory>` for each directory in `runs_root` on the picked port, bound to the loopback address, with the system Python 3. A cancelled run stops the server through the step's cleanup. |
| `session` | After `prepare` | Points the run's `dashboard` session at the picked port on the resource. |

| Input | Default | Meaning |
|---|---|---|
| `resource` | none | Cluster that holds the pipeline directories. |
| `repository` | this repository's SSH URL | Repository to clone. |
| `repository_branch` | `main` | Branch the dashboard is served from. |
| `dashboard_dir` | `~/activate-model-pipeline-dashboard` | Directory on the resource for the dashboard's own clone. The dashboard has its own clone so that updating it never changes the code of a pipeline run in progress. |
| `runs_root` | `~/activate-model-pipeline` | Directories whose runs the page shows, separated by spaces. Each is a pipeline directory, or a directory that holds several pipeline directories. A directory that does not exist yet is read once it does. |
| `hours` | `0` | Whole hours until the server stops and the dashboard run ends. `0` keeps it up until the run is cancelled. |

The server needs no GPU and none of the stage environments, and it writes nothing into a pipeline directory. Its inputs file names the resource and the directories to show:

```
{
  "resource": "pw://<user>/<cluster>",
  "repository_branch": "main",
  "runs_root": "~/activate-model-pipeline",
  "hours": 0
}
```

Register and launch it the same way as the pipeline workflow:

```
pw --context <context> workflows create --yaml workflows/dashboard.yaml \
  --display-name "Open Weight Model Pipeline Dashboard" \
  --description "One session showing every pipeline run on a resource" \
  open-weight-model-dashboard
pw --context <context> workflows run -i inputs.dashboard.mysite.json open-weight-model-dashboard
```

The session is listed under the dashboard run and by `pw sessions ls` as `<user>/<workflow>_<run number>_dashboard`, and opens in the browser from either place or with `pw sessions open`. It is a tunnel from the platform to the dashboard's port on the resource, behind the platform login. The page is read-only. It shows the run in progress first, or the latest one, and offers a choice when it finds more than one ([dashboard.md](dashboard.md)). The address of a chosen run carries `?run=<id>`, so a copied link opens the same run.

A dashboard for one run can still be started by hand in a pipeline directory, as [dashboard.md](dashboard.md) describes.

## Serving workflows

`workflows/serve-check.yaml` is a second workflow for a pipeline directory in which a model has been released. It updates the clone, builds the serving environment when it is missing (`SERVING=1 ./setup_envs.sh`) and runs `serve_check.sh`, which verifies the release, starts vLLM on a loopback port, replays the tool and safety cases through the gateway and stops the engine. The step fails on a failed release check, an engine that does not start, a released forbidden call or protected value, or a gateway verdict weaker than the offline one. `workflows/serve.yaml` runs `serve.sh`, which does the same and then starts the gateway for a deployment file in the pipeline directory. That run stays in the running state until it is cancelled or a process exits, and cancelling it stops the engine and the gateway. The inputs and the scripts' exit codes are in [serving.md](serving.md).

## What the resource needs

The resource needs an NVIDIA GPU with drivers, `git` with read access to the repository (an SSH key registered with GitHub for the default SSH URL), `openssl`, and `uv` on the `PATH` or in `~/.local/bin`. The release stage's verification with no network uses `unshare -rn`; on a host that does not allow an unprivileged network namespace that verification is recorded as not run. The first run builds three Python environments from the lock files, about 11 GB in total. Intake needs outbound access to the Hugging Face Hub and to Sigstore for signature verification, the guard model is downloaded by intake when the config names one, and the abliterate stage downloads Heretic's two prompt datasets from the Hub on first use.

Sizing for the first model, measured at 4-bit on a 24 GB card with about 6 GB free: evaluation peaks near 5 GB of GPU memory, the Heretic search near 3 GB, and the fine-tune at 3.4 GB with batch size 4. The 300-step fine-tune takes about nine minutes, each evaluation about two, the 40-trial Heretic search about forty, and the release stage under a minute without the GPU. Disk use per model is about three times the weight size (stock, abliterated and merged fine-tuned copies) plus the adapter.

The 29.3B parameter model of the same family needs the whole 24 GB card. It loads at 4-bit in 16.6 GB, evaluation peaks at 19.9 GB at batch size 4 and the fine-tune at 18.7 GB at batch size 2. Each evaluation takes about 15 minutes, the 40-trial search about four hours, the 300-step fine-tune about 70 minutes, and the whole workflow about seven hours. The three full-precision copies take 176 GB of disk ([results/granite-4.2-30b.md](results/granite-4.2-30b.md)).

The guard model of the first config (8B parameters) takes 16.8 GB on disk, stored once for all configs. At 4-bit it loads in about 10 seconds and holds 4.9 GB of GPU memory. On a 6 GB card it ran at `guard.batch_size` 1 with a peak of 5.3 GB, about 1.1 seconds per judged text, and about 15 minutes for 413 samples under two criteria; batch size 8 ran out of memory on that card. The driver sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for this stage unless the variable is already set.

## Restarting part of a run

Set `start_stage` to rerun from a stage with the outputs of earlier stages left in place. `gate` reuses existing abliterated weights and the list of trials already turned down, `finetune` reuses the gate result, `guard` reruns the guard model screen and the stages after it, `release` repeats the decision and signing on the existing fine-tuned weights and evaluations, `monitor` runs the check alone, and `report` rebuilds the summary from existing records. To run the refusal edit on a model whose earlier run skipped it, start at `baseline` or `abliterate` with `edit` set to `always`. To change the refusal ceiling without repeating the search, edit `heretic.max_refusal_rate` and run `scripts/04_abliterate.py <config> export` on the resource, then start the workflow at `gate`.

`start_stage` skips every stage before it. `reuse` keeps the output of a stage in the middle of the run while the stages around it run again, which serves a run that measures existing weights on changed evaluation sets. With `start_stage` `baseline` and `reuse` `weights`, the run evaluates the stock weights again, evaluates the kept edit at the gate, evaluates the kept fine-tuned weights, and then repeats the guard screen, the release decision with a new signature, the monitoring check and the report. With `reuse` `edit` the fine-tune runs again on the kept edit. A kept stage is marked `reused` in `runs/<name>/stages.jsonl` and the report and the signed decision record name the option.

Three conditions stop a run that keeps output. A kept stage whose output is missing from `models/<name>` or `runs/<name>` stops the run before the first stage (exit 2). With `reuse` `weights` the gate checks the kept edit once and exports no smaller edit: a `NO-GO` stops the run (exit 3), because the kept fine-tune was made from that edit. The run also stops (exit 3) when the kept fine-tune started from other weights than the gate cleared, or when the edit was exported again after the fine-tune was made.
