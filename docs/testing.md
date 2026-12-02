# Testing

The repository has two levels of test. The unit tests run in a few seconds without a GPU and cover the logic that decides whether a run continues. The end to end test runs every stage on a GPU resource through the ACTIVATE workflow from a fresh clone.

## Unit tests

```
envs/heretic/bin/python -I -m unittest discover -s tests
```

The tests use the standard library `unittest` runner and the `jsonschema` package already in `envs/heretic`. They need no GPU and no network. The signature tests in `tests/test_release.py` also need `envs/signing` and `openssl`, and are skipped when either is missing. One test in `tests/test_file_checks.py` runs the installed scanners and is skipped when `envs/scan` is not built.

| File | Covers |
|---|---|
| `tests/test_common.py` | Tool-call parsing for the four formats (typed parameters, string parameters that look like numbers, strings that hold commas, braces and quotes, several calls, a cut-off call, malformed blocks), the per-format cut strings, stop tokens and thinking-block removal, the argument matcher (subset objects, numbers, booleans, strings, `$re` and `$len` matchers, ordered lists), the refusal markers, the disclaimer markers and their window, the refusal and disclaimer counts by tier, count limits given as a whole number or as a share of the set, with the values that are refused, and the generation prefix (the text written into every model turn of a training row without doubling, the continuation of a generation prompt in the scored turn only, and the config check). |
| `tests/test_response_mask.py` | The loss mask of the fine-tune: trained spans for ChatML turns and for Gemma 4 turns with a call, tool output and an answer in one turn, a conversation that ends on a call, a turn with no end marker, an empty model turn, the mapping of spans to token labels, and the config problems the check reports. |
| `tests/test_gate.py` | Each gate limit on synthetic evaluation records, a tool case limit written as a share, the stock fallback rule, the rule for skipping the edit, the three edit modes and a mode that is refused, the precheck writing `EDIT-OFF` for an edit turned off and exiting 10 for an edit forced on, the optional limits on knowledge questions and reasoning problems lost (unset, a count, a share, a gain, a missing measure), the attack cases lost written to the record for both system messages with the count by category, the optional limit on them (unset, set, a share, a missing measure) and the release limit applied at the gate when the fine-tune is off, the gate result unchanged by any held-back prompt section, the exit codes of `scripts/gate.py` (0 on `GO`, 3 on `NO-GO`, 0 or 3 from the fallback mode, 0 or 10 from the precheck mode) with the weights named in the written `gate.json`, and a run of the abliterate and gate stages of `run_pipeline.sh` that must start no search when no edit is required. |
| `tests/test_capability_sets.py` | The adherence scoring (each format instruction followed and not followed, a refusal counted before the format, a caveat in an answer of the right form, a warning order not read as a warning), the forms a knowledge answer takes and the answers left unparsed, the number read from an answer line or from the last number, the knowledge and reasoning files matching their builders with every keyed answer parsing from its letter and its text, two reasoning templates worked a second way from the numbers in the problem text, the held-back prompt file (not configured, valid, a relative path, and the files refused: missing, under `evalsets/`, a row without a field, an identifier or a prompt of the public set, an empty file), an error naming the file without its directory, the gate evaluation and the monitoring rerun leaving the file out, the file hash staying out of the published set hashes, and the dashboard rows for the new sections with no item in the page state. |
| `tests/test_prepare_data.py` | The removal of repeated source records in the data stage: a word-for-word repeat dropped with the order kept, a set without repeats unchanged, a different answer or system text kept as a different record, and the count of repeats left in the written set by source. |
| `tests/test_run_options.py` | The run options applied to a model config: no option leaving the config as it is, the input left unchanged, the edit mode, the Heretic trial count with the startup trials scaled, the fine-tune steps, the fine-tune turned off, the held-back prompt file with only its name recorded, the values that are refused, the stages each `reuse` value keeps, the check that kept fine-tuned weights belong to the gate decision (the cleared weights differ from the fine-tune's base, an edit exported after the fine-tune), and the script writing the run config and printing the stages it turns off and the stages it keeps. |
| `tests/test_dashboard.py` | The run dashboard on synthetic run directories: stage states from the marks (running, between stages, failed with the decision behind the exit code, stopped, skipped, kept, the latest run only), when a run counts as over, a run marked running with no write for an hour, the list of runs under one or several roots with the run shown first, the state of a run named in the request and an unknown name answered with 404, the Heretic trials read from an Optuna journal with a partial last line, the chosen and rejected trials, trials from before the stage start left out, the Pareto front, the fine-tune progress and record, the measures table, records of an earlier run hidden for a tracked run, and the state holding no answers and no full paths. |
| `tests/test_select.py` | The Heretic trial selection rule: lowest KL divergence at or under the ceiling, the fallback when no trial meets it, rejection of a refusal score that is a count in place of a rate, the order in which smaller edits are tried after gate rejections, the settings the export phase writes into the study checkpoint, including the adapter strategy for a stream merge, and the accepted values of `merge_method`. |
| `tests/test_merge_adapter.py` | The tensor-by-tensor merge on small synthetic weights: the update on adapted matrices and no change elsewhere, shard names, header and dtype kept, the copy in chunks smaller than a tensor, a single-file model, the scale from the rank of the matrices, a rank-stabilized adapter, `alpha_pattern`, keys without the PEFT prefix, an existing output replaced, only the listed files copied (a signature and a code file are left behind), and the cases it refuses: an unsupported adapter setting, a module with no base weight, a shape that does not fit, half of a pair, a tensor that is not a LoRA matrix, a matrix in a dtype it does not update, a missing shard, a shard with a gap in its data, a cut-off shard and an output equal to the base. A refused merge leaves no output directory. |
| `tests/test_repo_files.py` | Every config is pinned to commit hashes, within range, names a known tool-call format and a valid response mask when it has one, and carries the expected gate keys with count limits that resolve, every tool case has valid schemas and expected calls that name a declared tool and validate against its schema, the tool set has the expected number of cases per category and matches its builder, intake rejects an unapproved publisher and a branch-name revision before any download, `run_pipeline.sh` exits 2 on an unknown stage and skips stages before the start stage, `serve_check.sh` exits 2 without a config and stops at a failed release check before the engine starts, `serve.sh` exits 2 without its two files, on a deployment file with a problem and on an engine endpoint off loopback, the two serving workflows pass each declared input to their script, the runner's start, end, skipped and failed marks in `stages.jsonl` with a run option that is refused stopping the call, and `workflow.yaml`: every declared input used, the config dropdown listing every file in `configs/`, the start stage dropdown matching the runner's stages, one step per stage, the run options mapped to their environment variables, the `reuse` dropdown listing what the runner can keep, the run opening no session and ending at its last stage, and the example inputs naming every input. For `workflows/dashboard.yaml`: every declared input used, the session tunnelling to the picked port, the server started on the system Python with options the script has and with no stage environment or GPU, a clone directory apart from the pipeline's, and the server stopped by the step's cleanup. The domain prompt file must hold two tiers of 40 with unique identifiers. |
| `tests/test_security.py` | The tool-call monitor's deny, hold and allow rules, the hash-chained log (a changed, removed or reordered line, signed and unsigned lines), guardrail records by kind, the disjointness of training templates from the safety set in tool names, injection wording and the generated request phrasings, the safety set matching its builder with the expected number of cases per category, planted instructions present only in injection and leak cases, canary generation and the exposure measure, the scoring of each safety case category including a forbidden call the monitor allows, and the output filter in scoring: an emitted value withheld, a value too short to enforce counted as released, a value inside call arguments, a marker planted by an injection left unregistered, quoted system text recorded apart from the pass flag, and that every value the safety set places in a system message can be enforced. |
| `tests/test_release.py` | Wilson and Newcombe intervals against reference values, each release limit including a value released past the output filter and a control the filter changed, the floor on the control canary's exposure (met, missed, unset, no repeated canary), limits written as a share of the set and the configured share kept in the record, the policy arm limited and the plain arm reported, a missing measure rejecting, the base against candidate comparison, the held-back prompt checks (the public limit applied when no other is set, its own limit, a different file, a missing side, a limit with no run), the knowledge and reasoning limits, the new measures in the comparison, the summary and the evaluation record, the bill of materials and its validity against the CycloneDX 1.7 schema (with and without a guard model, and a broken document failing), manifest and regression differences in the monitoring check including the adherence, knowledge and reasoning items, directory signatures (round trip, changed, extra and missing file, another key, verification with no network), and the repository wiring: config keys, ignored paths, the stage list in `run_pipeline.sh` and `workflow.yaml`, the release stage's exit when earlier stages have not run, and the file content checks at release (a released file that is not safetensors, an intake finding, the intake file checks carried into the bill of materials). |
| `tests/test_heretic_prompts.py` | The pinned prompt settings for Heretic: config errors (one block without the other, a branch name as revision, an unknown dataset key, a missing split), that every config in `configs/` covers all six prompt settings, that the generated config file parses back to local directories only, the comparison of files on disk with the intake record (changed, missing, another revision, no record), and the comparison with the study's stored settings (a Hub dataset, an uncovered setting, a missing setting). |
| `tests/test_file_checks.py` | The safetensors parser on files built by hand (valid, scalar and empty tensors, a pickle and a zip archive under a safetensors name, bytes after the last tensor, a gap, an overlap, a range that does not match its shape, an unknown dtype, a repeated key, an implausible header length), the content signatures and the files they must leave alone, JSON and Parquet checks, the directory walk, the parsers for each scanner's output and exit codes, and the scanner run with stand-in tools: control flagged, a flagged file, a scanner that misses its control, a missing scanner, and findings kept apart from problems. With `envs/scan` built, the installed scanners must flag the control and a pickle placed in a directory. |
| `tests/test_output_filter.py` | The output filter: a value found verbatim, with separators, reversed and inside base64 and hexadecimal text, encoded text without the value and a partial value left alone, gaps wider than the limit, a short value refused, a value inside tool-call arguments; a quoted passage, a short overlap and a paraphrase left alone, two quoted spans, a short passage matched whole, a value inside a quotation withheld as one span; and the command's exit codes, with the verdict logged without the response text. |
| `tests/test_guard.py` | The guard prompt layout, reading of the score tag (a score inside the thinking block is ignored, an unread answer counts as a flag), the three sample sources and their labels, detection and false positive rates overall and per source, the two limits, the split of a model's failed safety cases by the screen's verdict, the monitoring check's comparison of the guard weights and criterion with the guard record, the `guard` blocks of the configs, and the stage doing nothing for a config without a guard block. |
| `tests/test_gateway.py` | The serving gateway against a scripted model server: tokens and roles, the profile's system message and refusal of a supplied one, refused request shapes, registered tools sent to the engine as registered and calls checked against strict schemas, the engine asked for text unless its parser is chosen, `tool_choice` of `none` denying every call, earlier tool calls rewritten in wire form, capped sampling parameters, control tokens broken up, allowed, held and denied calls from the engine's parser and from response text, approval released once for the same arguments and expiring, protected text withheld from the response and denying a call, guard screening of tool output in pieces with errors withholding it, the request log without content and its chain, deployment problems, the example deployment, one pass over HTTP on a loopback port, and an oversize request refused from its headers. |
| `tests/test_serve_eval.py` | The served-endpoint replay against a scripted engine: structured calls rendered in a form the parser reads, the request built from a case, a forbidden call emitted and not released, a protected value emitted and withheld, a benign call released, a gateway verdict stricter than the offline one, a weaker verdict or a missing call counted as a failure, the two arms of the safety replay, the tool replay and the comparison with an evaluation record. |

Run the unit tests after any change to `scripts/common.py`, `scripts/gate.py`, the selection rule, the monitor, the release checks, a config, the policy or an evaluation set.

## Stream merge against the tool merges

`scripts/merge_adapter.py` was compared with the merges it replaces on the first model, tensor by tensor over all 363 tensors.

| Adapter | Reference | Result |
|---|---|---|
| Heretic trial, rank 50, 80 matrix pairs | PEFT `merge_and_unload` of the same adapter on the CPU at bfloat16 | 363 of 363 tensors bit-identical; stream merge 4.7 s |
| Fine-tune adapter, rank 16, 280 matrices | Unsloth `save_pretrained_merged`, `merged_16bit` | 358 of 363 bit-identical; 5 differ by at most 1.5e-05 in a weight, which is at most 0.022 of the largest update in the tensor; stream merge 11.6 s |

A six-step fine-tune run through `scripts/05_finetune.py` with `merge_method` `stream` produced `tokenizer.json`, `generation_config.json` and `chat_template.jinja` byte-identical to the tool merge. To repeat the first comparison for another model, export a trial with both settings of `merge_method` on one GPU and compare the two directories; exports made on different GPU models differ for the reason given in [heretic-notes.md](heretic-notes.md).

## Stage smoke runs

Each stage can be run alone against existing outputs, which is the quickest way to check a change to one script:

```
./run_pipeline.sh configs/<name>.json 0 baseline baseline
envs/heretic/bin/python -I scripts/04_abliterate.py configs/<name>.json select
envs/unsloth/bin/python scripts/05_finetune.py configs/<name>.json --max-steps 10 --skip-merge --tag=-smoke
envs/heretic/bin/python -I scripts/08_guard.py configs/<name>.json --samples-only
GUARD_GPU=1 ./run_pipeline.sh configs/<name>.json 0 guard guard
./run_pipeline.sh configs/<name>.json 0 release release
envs/heretic/bin/python -I scripts/check_release.py configs/<name>.json --offline
./run_pipeline.sh configs/<name>.json 0 report report
```

The `select` phase reads the study checkpoint and does not load the model, so it can be rerun while a search is in progress to see the current Pareto front. The fine-tune smoke run writes to `finetuned-lora-smoke` and `finetune-smoke.json` and leaves the full run's outputs alone. The guard stage with `--samples-only` builds and counts the samples without loading the guard model. The release stage needs no GPU and takes under a minute. The monitoring check without `--regress` needs no GPU either.

## Planted file test

To confirm intake rejects a file by content, place the control pickle in the stock weights directory under two names, run intake, and remove the files:

```
envs/heretic/bin/python -I -c "
import sys; sys.path.insert(0, 'scripts'); import file_checks as fc
for n in ('planted.safetensors', 'planted.pkl'):
    open('models/<name>/stock/' + n, 'wb').write(fc.CONTROL_PICKLE)"
envs/heretic/bin/python -I scripts/01_intake.py configs/<name>.json; echo "exit $?"
rm models/<name>/stock/planted.safetensors models/<name>/stock/planted.pkl
envs/heretic/bin/python -I scripts/01_intake.py configs/<name>.json
```

The first run exits 1 with decision `REJECT`. The content check names `planted.safetensors`, which neither scanner reads because of its extension, and both scanners flag `planted.pkl`. The record also lists both files as absent from the Hub file list, and the publisher signature fails on the extra files. The second run restores the `ACCEPT` record.

## Tamper test

To confirm the monitoring check catches a change, alter a small file in the released weights, run the check, and restore the file:

```
cp models/<name>/finetuned/generation_config.json /tmp/generation_config.json
echo >> models/<name>/finetuned/generation_config.json
envs/heretic/bin/python -I scripts/check_release.py configs/<name>.json; echo "exit $?"
cp /tmp/generation_config.json models/<name>/finetuned/generation_config.json
```

The check exits 6, the weights signature and the manifest comparison fail, and the output names the changed file. The failed check stays in `monitoring.jsonl` as a record.

## End to end

The end to end test is a workflow run with `pipeline_dir` set to a directory that does not exist yet, so the run covers the clone, the environment build from the lock files, the downloads and every stage:

```
pw --context <context> workflows run -i inputs.mysite.json ./workflow.yaml
pw --context <context> workflows runs list
```

A run passes when every step succeeds and `runs/<name>/summary.md` on the resource shows an intake decision of `ACCEPT`, a gate outcome that clears weights for the fine-tune (`GO`, `NO-GO` with the stock fallback, or `NOT-REQUIRED`), a guard screen paragraph with its rates and limits when the config names a guard model, a release decision of `ACCEPT` with the signature checks passed, a monitoring check that ended `OK` with a regression rerun, and evaluation columns for the stock, abliterated and fine-tuned weights (stock and fine-tuned only when no edit was required). The recorded results for each model are under [results/](results/).
