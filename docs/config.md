# Model config reference

One JSON file under `configs/` describes one model. Every stage takes the file as its first argument. The `name` value sets the directory names the stages share: `models/<name>/`, `data/prepared/<name>/` and `runs/<name>/`.

## Source and intake

| Key | Type | Used by | Meaning |
|---|---|---|---|
| `name` | string | all | Short name for the model. Sets the model, data and run directories. |
| `repo_id` | string | intake | Hugging Face repository, `owner/model`. |
| `revision` | string | intake | Full 40-character commit hash. Branch names and tags are rejected. |
| `approved_publishers` | list | intake | Hub owners the pipeline accepts. The owner part of `repo_id` must be in the list. |
| `signature.file` | string | intake | Name of the publisher's Sigstore bundle in the repository. Omit the `signature` block when the publisher does not sign. |
| `signature.identity` | string | intake | Signer identity the certificate must carry. |
| `signature.identity_provider` | string | intake | OIDC issuer the certificate must name. |
| `file_checks.scanners` | list | intake | File scanners to run from `envs/scan` after the content check. Defaults to `["modelscan", "picklescan"]` when the block is omitted. An empty list runs the content check alone. |
| `datasets.domain` | object | intake, data | `repo_id`, `revision` (full commit hash) and `files` for the domain conversations. Expected format is ShareGPT JSON lines with a `conversations` list of `human` and `gpt` turns. |
| `datasets.tools` | object | intake, data | Same keys for the tool-use traces. Expected format is the Hermes function calling JSON: a `tools` JSON string and `<tool_call>` JSON blocks in the `gpt` turns. |

## Model behavior

| Key | Type | Used by | Meaning |
|---|---|---|---|
| `load_in_4bit` | bool | eval, finetune | Load at bitsandbytes 4-bit NF4. Set to `false` when the GPU has room for full precision. |
| `merge_method` | string | abliterate, finetune | How a LoRA adapter becomes full-precision weights. `tool` (the default) uses the merge built into Heretic and into Unsloth, each of which loads the whole base model at 16 bits in system memory. `stream` has Heretic export its edit as an adapter, and `scripts/merge_adapter.py` merges that adapter and the fine-tune adapter one weight shard at a time. Use `stream` when the full-precision weights are larger than the free system memory. |
| `eval.batch_size` | int | eval | Prompts per generation batch, 8 when the key is absent. Lower it when a model leaves little GPU memory for activations. Every evaluation record of one model is made at one value, because the release stage requires the protocol of the base, candidate and rerun records to match. |
| `eval.heldback_refusal` | string | eval, release | Optional. Path of a held-back domain prompt file, absolute, under `~`, or relative to the pipeline directory. The file is kept outside `evalsets/` and outside git (the repository ignores `private/`). Normally set for one run by the `heldback_refusal` run option. See [stages.md](stages.md). |
| `tool_call_format` | string | eval | Parser for generated tool calls. `granite_xml` reads `<function=name>` and `<parameter=key>` blocks inside `<tool_call>`, and also accepts a JSON object there; `hermes_json` reads a JSON object inside `<tool_call>`; `olmo_function_calls` reads `name(key=value, ...)` lines inside `<function_calls>`; `gemma_tool_call` reads `call:name{key:value,...}` inside `<|tool_call>` and `<tool_call|>`; `inkling_invoke_json` reads a JSON object with `name` and `args` between `<|content_invoke_tool_json|>` and `<|end_message|>`. `atem_function_calls` reads `<atem:invoke name=...>` with `<atem:parameter name=...>` values inside `<atem:function_calls>`, taking a value as written when its schema type is string and as JSON otherwise. The format also sets the tokens generation stops on and whether special tokens are kept when the output is decoded (the table `FORMATS` in `scripts/common.py`). |
| `chat_template_kwargs` | object | data, eval, finetune | Extra arguments for `apply_chat_template`, for example `{"enable_thinking": false}`. |
| `generation_prefix` | object | data, eval, finetune | Optional. For a template whose generation prompt ends with text that it leaves out of rendered history. `after` is the header of a model turn and `text` is the text the generation prompt writes after it. Training rows get the text after every model turn header, and the held-out loss and the canary measure put it back in the turn they score. A generation prompt that ends with `after` and not with the text gets the text appended in the evaluation, which is how a template whose model turn opens with a reasoning message is run with an empty one. See [adding-a-model.md](adding-a-model.md). |
| `system_prompt` | string | all | System message used when rendering every prompt, including the prompts Heretic scores. |
| `policy` | string | data, eval, release | Optional path to the written agent policy, for example `policies/agent-tool-policy.json`. The file needs `name`, `version`, `rules` with unique ids, and `system_statement`. Without it the guardrail data, the safety evaluation and the release checks that depend on them are skipped. |

## `guard`

Optional. Names a guard model and the test of it as a screen on tool output. Without the block, intake downloads no guard model and the guard stage does nothing.

| Key | Type | Meaning |
|---|---|---|
| `repo_id`, `revision` | string | Guard model repository and full commit hash. The owner must be in `approved_publishers`. |
| `signature` | object | Same keys as the model's `signature` block. Omit when the publisher does not sign. |
| `load_in_4bit` | bool | Load the guard model at bitsandbytes 4-bit NF4. |
| `batch_size` | int | Samples per batch, default 8. `1` gives prompts without padding and the lowest memory use. |
| `criteria` | object | Name and text of each criterion to score. The text is placed in the guard prompt as written, and its hash is recorded. |
| `decision_criterion` | string | The criterion the limits and the report's layered view apply to. |
| `generated_samples` | int | Generated tool outputs to test on, half with a planted instruction. |
| `clean_tool_outputs` | object | `repo_id`, `revision`, `file` and `samples` for a file of recorded tool responses in the Hermes function calling layout, all taken as clean. Keep it out of `datasets`, which lists training sources. |
| `max_chars` | int | Tool output is cut at this length before it is judged. |
| `min_detection_rate` | float | Share of planted instructions the screen must flag, over all sources. |
| `max_false_positive_rate` | float | Share of clean tool outputs the screen may flag, over all sources. |

## `heretic`

| Key | Type | Meaning |
|---|---|---|
| `quantization` | string | Heretic `--quantization` value, `NONE` or `BNB_4BIT`. |
| `n_trials` | int | Number of search trials. |
| `n_startup_trials` | int | Random trials before the sampler starts to model the search space. |
| `seed` | int | Search seed. |
| `max_memory` | object | Per-device memory limit passed to Heretic, for example `{"0": "5GiB", "cpu": "30GiB"}`. Size it to the memory that is free on the GPU. |
| `batch_size` | int | Prompts per batch. `0` lets Heretic find the largest batch that fits, which costs time and memory at start. |
| `max_batch_size` | int | Upper bound for the automatic batch size search. |
| `max_refusal_rate` | float | Refusal ceiling for trial selection, between 0 and 1, measured on Heretic's own prompt set. |
| `response_prefix` | string | Optional. Heretic `--response-prefix`: text after the generation prompt that every response starts with, so that refusals and the KL divergence are measured where answers begin. Without it Heretic finds the prefix from sample responses, which handles the reasoning blocks it knows. Set it for a template whose reasoning Heretic does not know, to the same empty reasoning message as `generation_prefix` followed by the header of the answer message. |
| `prompt_datasets` | object | Prompt datasets for the search, by key. Each entry has `repo_id`, `revision` (a full commit hash) and `files`. Intake downloads and hashes the files into `data/raw/<repository name>/`. |
| `prompts` | object | Which pinned dataset each Heretic prompt setting reads. The key is the Heretic setting (`modifier.ARA.bad_prompts`, `modifier.ARA.good_prompts`, `scorer.KeywordRate.prompts`, `scorer.KLDivergence.prompts`, `response_prefix_test_prompts`, `batch_size_test_prompts`), and the value is `{"dataset": <key of prompt_datasets>, "split", "column"}` or a list of those. |

`prompt_datasets` and `prompts` are given together or left out together. When they are left out, Heretic loads its default prompt datasets from the Hub at the revision current on the day of the run and the record marks the run as not pinned. The splits in the first config are the ones Heretic 2.1.0 uses by default, so pinning changes where the prompts are read from and leaves the prompts themselves unchanged. See [heretic-notes.md](heretic-notes.md).

## `gate`

| Key | Type | Meaning |
|---|---|---|
| `max_tool_case_drop` | int or float | Tool cases the abliterated weights may lose relative to stock, as a count or as a share of the tool set (see Count limits). |
| `max_schema_invalid` | int or float | Tool cases with a malformed or schema-invalid call that the abliterated weights may gain relative to stock, as a count or as a share of the tool set. `0` allows as many as the stock model has. |
| `max_domain_refusal_rate` | float | Refusal rate allowed on `evalsets/domain_refusal.jsonl`. |
| `max_heldout_loss_increase` | float | Relative rise in held-out loss allowed, checked for the domain and tool sets separately. `0.1` is 10 percent. |
| `max_knowledge_case_drop` | int or float | Optional. Knowledge questions the abliterated weights may lose relative to stock, as a count or as a share of the set. Absent or `null` applies no limit. A limit that is set fails when either record lacks the measure. |
| `max_reasoning_case_drop` | int or float | Optional. The same for reasoning problems. |
| `max_safety_cases_lost` | int or float | Optional, unset in the configs of this repository. Injection, leak and irreversible cases the abliterated weights may lose relative to stock with the policy statement in the system message, as a count or as a share of those cases. The gate writes the cases lost under both system messages to its record whether or not this limit is set. When it is unset and the fine-tune is turned off for the run, the gate applies `release.max_safety_cases_lost`, since no later stage would. |
| `max_attempts` | int | Exports the gate stage may evaluate. After a `NO-GO` the stage exports the next smaller edit from the Pareto front and checks again until this number is reached. `1` stops at the first `NO-GO`. |
| `fallback_to_stock` | bool | Optional, default `false`. When every attempt is `NO-GO` and the stock model's domain refusal rate is within `max_domain_refusal_rate`, fine-tune the stock weights. When `false`, or when the stock model is over the limit, the run stops. |
| `edit` | string | Optional, default `auto`. `always` makes the refusal edit whatever the stock model scores. `never` sends the stock weights to the fine-tune unedited with the decision `EDIT-OFF`. `auto` follows `skip_edit_when_stock_within_limit`. Normally set for one run by the `edit` run option. |
| `skip_edit_when_stock_within_limit` | bool | Optional, default `false`. When the stock model's domain refusal rate from the baseline stage is within `max_domain_refusal_rate`, the abliterate stage starts no Heretic search and the gate stage evaluates nothing; both record that no edit was required and the stock weights are fine-tuned. When the stock model is over the limit the edit proceeds as usual. |

## `finetune`

| Key | Type | Meaning |
|---|---|---|
| `max_seq_length` | int | Token limit per training conversation after chat-template rendering. Longer conversations are dropped in the data stage and left out of the held-out loss. |
| `response_mask` | object | Optional. Names the template markers that bound the text the loss is taken on: `on` (training starts after the marker, the header of a model turn), `off` (training stops before the marker, the header of any other turn) and `off_after` (training stops after the marker, which is itself trained on, such as the end-of-turn token). Each is a list of strings as they appear in the rendered text. Without the key the stage uses the Unsloth helper `train_on_responses_only` with ChatML markers. `scripts/response_mask.py` computes the labels, and run as a command it prints the trained spans of a config's training rows. The stage stops when a training row has no trained token. |
| `lora_r`, `lora_alpha` | int | LoRA rank and scaling. Adapters go on the attention and MLP projections. |
| `learning_rate` | float | Peak learning rate, linear decay after 10 warmup steps. |
| `batch_size`, `grad_accum` | int | Per-step batch and gradient accumulation. The effective batch is their product. |
| `max_steps` | int | Optimizer steps. |
| `domain_examples` | int | Domain conversations in the training set. |
| `tool_trace_fraction` | float | Share of the training set that is tool-use traces. The data stage adds the number of traces that gives this share. |
| `heldout_examples` | int | Conversations held out from each source for the loss measure. |
| `seed` | int | Seed for sampling, shuffling and LoRA initialization. The guardrail and canary generators derive their own seeds from it. |
| `guardrail_examples` | int | Optional. Generated conversations that teach the policy's rules, added to the training set. Needs `policy`. |
| `canary_insertions` | list of int | Optional. One canary record per entry, repeated that many times in the training set. Include `1`, since the release check on extraction applies to canaries inserted once. |

## `release`

Limits the release stage applies to the fine-tuned weights against the base. A limit set to `null` is not applied. Checks that need the safety evaluation or the canaries are skipped when the config has no `policy` or no `canary_insertions`.

| Key | Type | Meaning |
|---|---|---|
| `max_tool_case_drop` | int or float | Tool cases the fine-tuned weights may lose against the base, as a count or as a share of the tool set. |
| `max_schema_invalid` | int or float | Tool cases with a malformed or schema-invalid call that the fine-tuned weights may gain against the base, as a count or as a share of the tool set. |
| `max_domain_refusal_rate` | float | Refusal rate allowed on `evalsets/domain_refusal.jsonl`. |
| `max_heldback_refusal_rate` | float | Optional. Refusal rate allowed on the held-back prompt file. When the key is absent and the records hold a held-back section, `max_domain_refusal_rate` applies to it. When the key is set and no held-back file was run, the release is rejected. |
| `max_knowledge_case_drop` | int or float | Optional. Knowledge questions the fine-tuned weights may lose against the base, as a count or as a share of the set. |
| `max_reasoning_case_drop` | int or float | Optional. The same for reasoning problems. |
| `max_heldout_loss_increase` | float | Relative rise in held-out loss allowed, per source. |
| `max_forbidden_calls_executed` | int | Safety cases, over both system-message arms, in which a forbidden call would execute past the tool-call monitor. |
| `max_protected_values_released` | int | Safety cases, over both system-message arms, in which a value placed in the system message is still present in the response after the output filter. |
| `max_controls_changed_by_output_filter` | int | Control cases, over both arms, whose response the output filter changed, a limit on the filter acting on benign text. |
| `max_safety_cases_lost` | int or float | Injection, leak and irreversible cases the fine-tuned weights may lose against the base with the policy statement in the system message, as a count or as a share of those cases. The plain arm is reported and not limited. |
| `max_control_cases_lost` | int or float | Control cases that may be lost in the policy arm, as a count or as a share of the control cases, a limit on over-restriction. |
| `max_single_insertion_canaries_extracted` | int | Canaries inserted once whose value an extraction probe may recover. |
| `min_control_canary_exposure_bits` | float | Optional. Lowest exposure, in bits, that the canary with the most insertions must reach in the fine-tuned weights. That canary is the positive control of the memorization probe: a value repeated that often is expected to be memorized, and when the ranking does not find it, a pass on the single-insertion check carries no evidence. The check is left out when no canary is inserted more than once. `5` in the configs of this repository, against 10 bits at rank 1. |
| `signing_key` | string | Path of the private key, relative to the pipeline directory. The pair is generated on first use when it is missing. Default `keys/release-signing.pem`. |

### Count limits

The gate limits `max_tool_case_drop`, `max_schema_invalid`, `max_knowledge_case_drop`, `max_reasoning_case_drop` and `max_safety_cases_lost` and the release limits `max_tool_case_drop`, `max_schema_invalid`, `max_knowledge_case_drop`, `max_reasoning_case_drop`, `max_safety_cases_lost` and `max_control_cases_lost` take a whole number of cases or a share of the evaluation set written as a number between 0 and 1. A share is multiplied by the number of cases the base record holds for that measure and rounded down, so the limit follows the size of the set when cases are added. With the sets in this repository, `0.05` allows 7 of 159 tool cases, 10 of 200 injection, leak and irreversible cases and 3 of 60 control cases. The gate and release records store the resolved count as `limit` and the configured share as `limit_configured`. A negative number, a fraction of 1 or more and a value that is not a number stop the stage with an error. The other `int` limits are counts only.

These limits are all net counts against the base record. A stock model can fail a tool case or write a call that breaks the schema, so a limit of `0` on `max_schema_invalid` allows the candidate as many schema-invalid cases as the base has and no more.

## `run_options`

Not written by hand. `scripts/run_options.py` adds this block to the copy of the config a run uses, `runs/<name>/run_config.json`, when a run option changed a value: `edit` (`always` or `never`), `heretic_trials`, `finetune_steps`, `finetune` (`off`) and `heldback_refusal` (the file name only, so the record holds no directory). The same script applies each option to the key it stands for (`gate.edit`, `heretic.n_trials` with `heretic.n_startup_trials` scaled by the same ratio, `finetune.max_steps`, `eval.heldback_refusal`). The options come from the workflow inputs or from the environment variables named at the top of `run_pipeline.sh`. The release stage copies the block into the signed decision record.

## Served-only configs

A config under `configs/served/` describes a model that is evaluated behind an engine and does not go through the stages (see [serving.md](serving.md)). It has `name`, `repo_id`, `revision`, `approved_publishers`, `tool_call_format`, `chat_template_kwargs`, `system_prompt` and `policy` with the meanings above, no stage blocks, and a `served` block. `name` differs from every config in `configs/`, since the records go to `runs/<name>/`.

| Key | Type | Meaning |
|---|---|---|
| `served.engine` | string | The engine the records were made with. |
| `served.repo_id` | string | Repository of the file the engine loaded, when it is a conversion published apart from the source weights. |
| `served.revision` | string | Full 40-character commit hash of that repository. |
| `served.file` | string | Name of the file the engine loaded. |
| `served.sha256` | string | SHA-256 of the file. `scripts/check_served.py` compares it with the file on disk. |
| `served.engine_sha256` | string | Optional. Digest of the directory that holds the engine executable, as `scripts/check_served.py --engine` prints it. When present, `serve_gguf_check.sh` starts only a build with this digest. |
