# Testing

The repository has two levels of test. The unit tests run in under a second without a GPU and cover the logic that decides whether a run continues. The end to end test runs every stage on a GPU resource through the ACTIVATE workflow from a fresh clone.

## Unit tests

```
envs/heretic/bin/python -I -m unittest discover -s tests
```

The tests use the standard library `unittest` runner and the `jsonschema` package already in `envs/heretic`. They need no GPU and no network.

| File | Covers |
|---|---|
| `tests/test_common.py` | Tool-call parsing for both formats (typed parameters, string parameters that look like numbers, several calls, a cut-off call, malformed blocks), the argument matcher (subset objects, numbers, booleans, strings, `$re` and `$len` matchers, ordered lists) and the refusal markers. |
| `tests/test_gate.py` | Each gate limit on synthetic evaluation records, the stock fallback rule, and the exit codes of `scripts/gate.py` (0 on `GO`, 3 on `NO-GO`, 0 or 3 from the fallback mode) with the weights named in the written `gate.json`. |
| `tests/test_select.py` | The Heretic trial selection rule: lowest KL divergence at or under the ceiling, the fallback when no trial meets it, rejection of a refusal score that is a count in place of a rate, the order in which smaller edits are tried after gate rejections, and the settings the export phase writes into the study checkpoint. |
| `tests/test_repo_files.py` | Every config is pinned to commit hashes, within range and carries the expected gate keys, every tool case has valid schemas and expected calls that name a declared tool, intake rejects an unapproved publisher and a branch-name revision before any download, and `run_pipeline.sh` exits 2 on an unknown stage and skips stages before the start stage. |

Run the unit tests after any change to `scripts/common.py`, `scripts/gate.py`, the selection rule, a config or an evaluation set.

## Stage smoke runs

Each stage can be run alone against existing outputs, which is the quickest way to check a change to one script:

```
./run_pipeline.sh configs/<name>.json 0 baseline baseline
envs/heretic/bin/python -I scripts/04_abliterate.py configs/<name>.json select
envs/unsloth/bin/python scripts/05_finetune.py configs/<name>.json --max-steps 10 --skip-merge --tag=-smoke
./run_pipeline.sh configs/<name>.json 0 report report
```

The `select` phase reads the study checkpoint and does not load the model, so it can be rerun while a search is in progress to see the current Pareto front. The fine-tune smoke run writes to `finetuned-lora-smoke` and `finetune-smoke.json` and leaves the full run's outputs alone.

## End to end

The end to end test is a workflow run with `pipeline_dir` set to a directory that does not exist yet, so the run covers the clone, the environment build from the lock files, the downloads and every stage:

```
pw --context <context> workflows run -i inputs.mysite.json ./workflow.yaml
pw --context <context> workflows runs list
```

A run passes when every step succeeds and `runs/<name>/summary.md` on the resource shows an intake decision of `ACCEPT`, a gate outcome that clears weights for the fine-tune (`GO`, or `NO-GO` with the stock fallback), and evaluation columns for the stock, abliterated and fine-tuned weights. The recorded results for each model are under [results/](results/).
