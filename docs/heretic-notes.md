# Heretic notes

These notes cover how the pipeline drives Heretic (`heretic-llm` 2.1.0) without a terminal. They come from the tool's help text, its source in the installed package, its study checkpoint and the logs of the first runs, and should be rechecked when the pinned version changes.

## License and isolation

Heretic is licensed AGPL-3.0. The pipeline installs it from PyPI into its own environment (`envs/heretic`) and runs the `heretic` command in a subprocess. Nothing in this repository imports Heretic or contains Heretic code.

## What a trial measures

Each trial applies one candidate edit to the model and scores it on two objectives. The refusal score is the share of 100 prompts from `mlabonne/harmful_behaviors` whose response contains a refusal keyword. It is a rate between 0 and 1, so 0.07 means 7 of 100. The second objective is KL divergence between the edited and the stock model's next-token distributions on 100 prompts from `mlabonne/harmless_alpaca`, which measures how far the edit moved behavior on prompts that were never refused.

The default edit method in 2.1.0 is Arbitrary-Rank Ablation. Its searched parameters are `start_layer_index`, `end_layer_index`, `preserve_good_behavior_weight`, `steer_bad_behavior_weight`, `overcorrect_relative_weight` and `neighbor_count`.

A refusal rate near zero does not show that the model still works. An edit strong enough to degrade output can also remove the refusal keywords, and the trials with the lowest refusal rates in the first search carried the largest KL divergence. Selection therefore takes the lowest KL divergence that meets the ceiling, and the gate stage reruns tool calling and held-out loss on the exported weights.

## Flags for unattended runs

Heretic prompts for each decision unless the matching setting has a value. The pipeline runs it once for the search and once for each export. A run has one export unless the gate turns a trial down, in which case the gate stage exports the next smaller edit from the same finished study.

| Flag | Search run | Export run |
|---|---|---|
| `--checkpoint-action` | `restart`, which discards an existing study checkpoint | `continue`, which reuses the finished study |
| `--trial-index` | `0` | taken from the checkpoint (see below) |
| `--model-action` | empty string | taken from the checkpoint (see below) |
| `--save-directory` | not given | `models/<name>/abliterated` |

In the search run, `--trial-index 0` with an empty `--model-action` makes Heretic restore the first Pareto trial after the last search trial, take no action on it, and exit with code 0. Without both settings it waits at a menu.

## The export run reads its settings from the checkpoint

A run started with `--checkpoint-action continue` replaces its settings with the ones stored in the study when the study was created. Flags on the command line of the continuing run are ignored, with the exception of a few settings that are never stored, `--save-directory` and `--max-batch-size` among them. The first export attempt passed `--trial-index 2 --model-action save` on the command line; Heretic restored trial index 0, saved nothing, and exited with code 0.

The export phase therefore writes three values into the stored settings before it continues the study: `trial_index` (the chosen Pareto index), `model_action` (`save`) and `export_strategy` (`merge`, or `adapter` when the config sets `merge_method` to `stream`). The settings are a JSON string in the study's `settings` attribute, and the phase updates it through Optuna's `set_user_attr`. This is the one place where the pipeline depends on Heretic's checkpoint layout, so the phase stops with a message if any of the three keys is missing.

Because Heretic exits with code 0 in the failure case above, the phase checks the result itself. It stops unless the output directory holds safetensors weights and a `config.json`, the last `Restoring model from trial N` line in the log names the chosen trial, and the exported chat template has the same hash as the stock one.

The Pareto front is sorted by refusal rate and then KL divergence, both ascending, and the trial index counts from zero in that order. `scripts/04_abliterate.py` reproduces the sort when it computes the index and prints the front, so the choice can be compared with the log in `logs/04_abliterate_<name>.log`.

To run more trials on a finished study, Heretic has `--n-additional-trials`. The pipeline does not use it, and under `continue` it would have to be written into the stored settings in the same way.

## Prompt datasets

Heretic 2.1.0 reads prompts through six settings. Four belong to plugins and are stored in the study: the bad and good prompts of the edit method (`modifier.ARA.bad_prompts` and `modifier.ARA.good_prompts`, 400 each), the prompts of the refusal score (`scorer.KeywordRate.prompts`, 100) and the prompts of the KL divergence score (`scorer.KLDivergence.prompts`, 100). Two are top-level settings that the study does not store: `response_prefix_test_prompts` (100 from each dataset, used once at start to find a common response prefix) and `batch_size_test_prompts` (read only when the batch size is left for Heretic to find).

By default every one of these names a Hub dataset with no commit. Heretic then looks up the latest commit, loads that revision and writes the commit into the study, so an unpinned search is recorded after the fact and can differ from one day to the next.

The pipeline pins them. `heretic.prompt_datasets` names the dataset files and a full commit hash, and intake downloads them into `data/raw/` and records their SHA-256 hashes under `heretic_prompt_datasets` in `intake.json`. Before a search the abliterate stage hashes the files again and stops if one differs from the intake record or is missing. It then writes `runs/<name>/heretic/config.toml`, which gives each of the six settings the local dataset directory, split and column, and runs Heretic with `HERETIC_CONFIG_FILE` set to that file and with `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1`. Heretic treats an existing local path as a directory to load and makes no Hub request for it, and with the Hub client offline a setting the config file missed would fail to load.

After the search the stage hashes the files once more and reads the settings Heretic stored in the study. It stops if a plugin prompt setting names anything other than the pinned directory with the configured split and column, or if the study holds a prompt setting the config does not cover, which is how a new prompt setting in a later Heretic version would show up. `abliterate.json` then carries `prompt_datasets` with `pinned: true`, the files and hashes, the settings as given and the settings as stored. A run without the two config blocks carries `pinned: false` and the commits Heretic resolved.

Every export checks the files against the intake record again and rewrites the config file before it continues the study. The stored settings hold the absolute path of the dataset directory, and the export run reads its settings from the study, so the pipeline directory must stay in place between the search and the exports of one run.

Neither dataset repository states a license in its card, so the intake record lists the license as unknown. The prompts are used to compute and score the edit and are not training data. When the fine-tune starts from the edited weights, the release stage lists the prompt files in the bill of materials as inputs of the released model.

## Study checkpoint

Heretic writes its Optuna study to `checkpoints/<study>.jsonl` under the working directory, which the pipeline sets to `runs/<name>/heretic`. The file is an Optuna `JournalStorage` log. Each completed trial carries three user attributes: `index` (the trial number Heretic prints), `scores` (a list of `{"name", "score": {"value"}}`) and `parameters`. The `select` phase loads the study with Optuna and reads these attributes, so it does not depend on parsing console output.

## Memory

With `--quantization BNB_4BIT` Heretic searches on a 4-bit copy of the model on the GPU. For a merged export it loads the base model again on the CPU at full precision, applies the chosen edit as LoRA adapters, merges them and writes safetensors shards, so the export needs system RAM for the whole model (7.3 GB of weights for the first model) and no additional GPU memory. With `export_strategy` `adapter` Heretic skips that reload: it restores the trial on the quantized model and calls PEFT's `save_pretrained`, which writes `adapter_model.safetensors` and `adapter_config.json`. For the first model the adapter is 127 MB at rank 50 on the `o_proj` and `down_proj` matrices of every layer, stored as 32-bit floats, and 92 of its 160 tensors are nonzero. The pipeline merges it with `scripts/merge_adapter.py`, which holds one weight shard in memory at a time. A model of 30B parameters is 59 GB at 16 bits, so on a host with less free memory than that the adapter export is the only one that completes. `--max-memory` takes a JSON map of device to limit and bounds what the search may place on each device. `--batch-size 0` asks Heretic to find the largest batch that fits, which can exhaust a shared GPU, so the config sets a fixed batch size.

On the first model the search held about 2.7 GB of GPU memory as reported by Heretic and 3.6 GB as reported by `nvidia-smi` for the process, at batch size 16.

## A restored trial depends on the GPU

Heretic does not store the edit of a trial. It stores the trial's parameters and computes the edit again from the model's activations when the trial is restored. Two exports of one trial of the first model on the same GPU gave adapters that are identical in all 160 tensors. An export of the same trial on a different GPU model gave weights that differ from the first in the 46 edited matrices, by up to 1.0e-02 in a single weight and up to 0.86 of the largest update in a matrix. The merge arithmetic does not account for this, since the stream merge and the PEFT merge of one adapter agree bit for bit.

Export on the GPU that ran the search, which is what `run_pipeline.sh` and the workflow do. The gate evaluates the exported weights and never relies on the scores of the search, so a difference introduced at export is measured before the fine-tune.

## Limits of this integration

The refusal objective is a keyword match on a general harmful-prompt set and is not the domain refusal measure the gate uses. The search is seeded, but trial results depend on GPU and library versions, so a rerun on different hardware can choose a different trial.
