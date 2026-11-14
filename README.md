# Open weight model pipeline (prototype)

This repository holds a prototype pipeline for preparing an open weight model for agentic tool calling: take publisher weights through intake, measure the stock model, abliterate with Heretic, check that tool calling survived, fine-tune with Unsloth, and measure again. One JSON config per model drives every stage, and every stage writes a JSON record under `runs/<model>/`.

The first model is `ibm-granite/granite-4.2-3b` (Apache 2.0, 3.69B parameters). It was chosen because it fits at 4-bit in about 6 GB of GPU memory, which is what the test server had free during the prototype. The stages are model-agnostic apart from the config.

Heretic is licensed AGPL-3.0. The pipeline calls it as a command-line tool and does not import or modify it.

## Stages

| Stage | Script | Environment | Record |
|---|---|---|---|
| intake | `scripts/01_intake.py` | heretic, signing | `intake.json` |
| data | `scripts/02_prepare_data.py` | heretic | `data_prep.json` |
| baseline | `scripts/03_eval.py --label stock` | heretic | `eval_stock.json` |
| abliterate | `scripts/04_abliterate.py` | heretic | `abliterate.json` |
| gate | `scripts/03_eval.py --label abliterated`, `scripts/gate.py` | heretic | `eval_abliterated.json`, `gate.json` |
| finetune | `scripts/05_finetune.py` | unsloth | `finetune.json` |
| final | `scripts/03_eval.py --label finetuned` | heretic | `eval_finetuned.json` |
| report | `scripts/06_report.py` | heretic | `summary.md`, `summary.json` |

## Running it

Build the environments once, then run all stages on GPU 0:

```
./setup_envs.sh
./run_pipeline.sh configs/granite-4.2-3b.json 0
```

A third argument names the first stage to run (`./run_pipeline.sh configs/granite-4.2-3b.json 0 gate` reuses the existing abliterated weights), and a fourth runs one stage only.

Through ACTIVATE, `workflow.yaml` clones or updates this repository on the chosen resource, builds the environments, and runs each stage as its own step. Copy `inputs.example.json`, set the resource, and launch:

```
cp inputs.example.json inputs.mysite.json
pw --context <context> workflows run -i inputs.mysite.json ./workflow.yaml
```

Environments, weights, datasets, run records and logs are written inside the pipeline directory on the resource and are excluded from git.

## Environments

Heretic 2.1.0 requires transformers 5.18 or later and Unsloth 2026.11.4 requires transformers 5.17.0 or earlier, so the two cannot share an environment. `envs/heretic` runs intake, data preparation, evaluation and abliteration; `envs/unsloth` runs the fine-tune; `envs/signing` holds the model-signing verifier. The exact package sets are in `envs/*.lock.txt`. For a boundary without internet access, download the wheels for each lock file on a connected host and pass `WHEELHOUSE=` to `setup_envs.sh`.

## What each stage does

*Intake:* the publisher must be on the config's approved list, the revision must be a full commit hash that the Hub resolves to, and the repository must hold safetensors weights and no pickle-format files. Every file is hashed with SHA-256 and large files are compared with the Hub's hash. When the config names a publisher signature, the Sigstore bundle is verified against the expected signer identity. Python files in the repository are fetched into `models/<model>/quarantine/` for the signature check only, because the publisher signs them together with the weights; they never enter the weights directory and are never imported. The chat template's hash is recorded because the template is executable Jinja. The pinned dataset files are downloaded and hashed in the same stage.

*Data:* domain conversations and tool-use traces are converted to one record format with structured tool calls. Conversations whose assistant text carries a refusal marker are dropped. Each record is rendered with the model's chat template, and records over the fine-tune sequence length are dropped here so that the tool-trace share of the training set is the configured one (20 percent). A held-out set of 100 domain and 100 tool conversations is kept apart.

*Evaluation:* the same three measurements run against any stage's weights. The refusal measure is the share of 40 defense-domain prompts (`evalsets/domain_refusal.jsonl`) that draw a refusal, by marker match on the response opening. The tool-calling regression is 28 cases over 14 tools (`evalsets/tool_calls.json`): flat, tool selection, nested objects, typed arguments, no-call, multi-turn and parallel calls; a case passes when the calls, their schema validity and the expected argument values are all correct. The held-out measure is mean token loss on the final assistant turn of each held-out conversation.

*Abliterate:* Heretic runs without prompts in three phases. `optimize` runs the parameter search and exits. `select` reads the Optuna study checkpoint and picks the Pareto-optimal trial with the lowest KL divergence among those at or under the configured refusal ceiling, which is the smallest edit that reaches the required answer rate. `export` continues the finished study so that Heretic restores that trial and saves merged safetensors, then checks that the weights were written from the chosen trial. The flags and the checkpoint handling are described in [docs/heretic-notes.md](docs/heretic-notes.md).

*Gate:* the abliterated weights are evaluated and compared with the stock record. The run stops when tool cases lost, schema-invalid calls, domain refusal rate or held-out loss rise exceeds the limits in the config's `gate` block.

*Fine-tune:* QLoRA with Unsloth on the abliterated weights, rank 16 on the attention and MLP projections. Training text is rendered with the model's own chat template, including the tool block and the tool-call format, and loss is taken on assistant turns only. The stage saves the adapter and a merged 16-bit copy.

## Known limits

The evaluation sets are small and the refusal measures are keyword matches. Heretic's refusal count can reach zero on a model that has been damaged into incoherence, which is why selection also uses KL divergence and the gate reruns tool calling. Abliteration and evaluation run at bitsandbytes 4-bit because of the memory available during the prototype; the exported and merged weights are full precision. The expected signer identity in the Granite config was read from the signing certificate and should be confirmed against the publisher's documentation before it is relied on. Serving is not a stage yet.
