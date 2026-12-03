# Run dashboard

`scripts/dashboard.py` serves one read-only web page that shows one run at a time. It has two modes.

![Run header and stage table of the Gemma 4 31B run](figures/screenshots/dashboard-overview.png)

*Every run on a resource:* with `--runs-root` the server shows every run it finds under the named directories and the page offers a choice of run. This is the mode of the dashboard workflow, `workflows/dashboard.yaml`, whose run and session are separate from every pipeline run ([activate-workflow.md](activate-workflow.md)). The mode needs no model config and no stage environment, so the server runs on the system Python 3, can be started before the first pipeline run and stays up across runs:

```
python3 -I scripts/dashboard.py --runs-root ~/pipeline-runs --port 8765
```

*One run:* given a model config, the server shows that model's run in the pipeline directory it is started in, during the run or after it:

```
envs/heretic/bin/python -I scripts/dashboard.py configs/<name>.json --port 8765
```

The server binds to the loopback address unless `--host` names another. `--exit-after SECONDS` stops it after that time in either mode, and `--exit-after-run-end SECONDS` stops the one-run mode that long after its run ends.

## Several runs

A root given with `--runs-root` is a pipeline directory, or a directory whose subdirectories are pipeline directories. The option can be repeated. A run is a directory `runs/<name>/` that holds stage marks or a stage record, and its id on the page is `<pipeline directory name>/<name>`. The server looks for runs again on each request for the list, so a run started after the server appears without a restart, and a root that does not exist yet is read once it does.

The page first shows the run in progress that started last, or with none in progress the run with the latest activity. With more than one run the header holds a picker that lists each run with its state: running with its current stage, finished or stopped with the day and time, or not started. Choosing a run writes `?run=<id>` into the address, so a reload or a copied link opens the same run.

A run whose marks say it is running and whose files have not changed for an hour is listed as marked running with no activity, and its page carries a notice with the age of its last write. That is the state a cancelled workflow run or a restarted machine leaves behind, since the stage then ends without its end mark.

## Edit and fine-tune loops

A loop run outside the numbered stages, such as the one in `scripts/inkling2_loop/`, writes its records in several places. `scripts/inkling2_loop/loop_record.py` collects their counts into one file, `loop.json`, from a manifest that names the records of each set of weights, each fine-tune, each generation run and the steps of the loop (the manifest's format is in the script's docstring):

```
python3 -I scripts/inkling2_loop/loop_record.py <loop directory>/loop_manifest.json
```

A root given with `--runs-root`, or a subdirectory of one, that holds `loop.json` appears in the run picker as `<directory>/loop`. Its page has tiles for where the loop stands, the weights measured, the fine-tunes, the generated rows kept and the domain refusals of the first and last measured weights; the stage table with one row per step of the manifest; the measures table with one column per set of weights, each in the color of its kind (stock, edited or fine-tuned); one loss chart per fine-tune; and a table of the generation runs with the rows kept by kind and dropped by reason. With more than four columns a measure cell shows its bar and count, and the share and interval are in its tooltip.

The file holds counts, shares, losses and times only, so it can be copied to another host and shown there without the evaluation sets or the weights. Run the script again after a record changes; the server reads the file again when its modification time changes.

![Measures by weights of the Inkling 2 Mini loop](figures/screenshots/loop-measures.png)

## What the page of a pipeline run shows

| Panel | Contents | Source |
|---|---|---|
| Tiles | Run state and current stage, elapsed time, Heretic trials done of the total, fine-tune steps done of the total, domain prompts refused by the latest weights, the release decision. The run options in effect are listed beside the model name, including what the run kept from an earlier one. | all of the below |
| Stages | One row per stage with its status (pending, running, done, failed, stopped, skipped, or kept from an earlier run), duration and a detail line. A running evaluation shows its section and count. A failed gate or release names the decision behind the exit code. | `runs/<name>/stages.jsonl`, `eval_progress.json` |
| Refusal edit search | One point per completed Heretic trial, with refusals on Heretic's own prompt set against KL divergence from the stock model. The Pareto front is drawn as a line, the exported trial is marked, and trials the gate turned down are marked. The time per trial and the time left are estimated from the trials so far. | Heretic's Optuna journal under `runs/<name>/heretic/checkpoints/`, `abliterate.json` |
| Fine-tune training loss | Mean training loss on answer tokens against the step, with the step rate and the time left. | `finetune_progress.json`, `finetune.json` |
| Measures by weights | One column each for the stock, abliterated and fine-tuned weights: domain refusals in total and by tier, answers opening with a disclaimer, held-back domain prompts refused, adherence cases passed and the count failed for each reason, knowledge questions and reasoning problems correct, tool cases, held-out loss, attack cases and controls under both system messages. A row appears when one of the records holds its measure. | `eval_<label>.json` |
| Gate and release decision | Each check with its value, its limit and whether it passed, and the decision. Under the gate's checks, the attack cases the edit lost under each system message, with the categories that changed, marked when no gate limit applies to them. | `gate.json`, `release.json` |
| GPU memory | Used and total memory and utilization per GPU. | `nvidia-smi` |
| Run log | The last lines of the run's log, with progress bars collapsed. | `logs/pipeline_<name>.log` |

Both charts have a table view with the same values, and a point or a step under the pointer shows its values. The measures table draws one row for each measure in the state and one column for each set of weights, in the order stock, abliterated, fine-tuned, so a measure added to the state appears without a change to the page. A section the state does not carry is left out. The page follows the browser's light or dark setting, or `?theme=light` or `?theme=dark` in the address, and reads the state again every 5 seconds during a run.

The screenshots show the Gemma 4 31B run recorded in [results/gemma-4-31b.md](results/gemma-4-31b.md): the Heretic search chart with the fine-tune loss, and the measures table with the gate's limit on the domain refusal row.

![Heretic search chart and fine-tune training loss](figures/screenshots/dashboard-search-and-loss.png)

![Measures by weights for stock, abliterated and fine-tuned weights](figures/screenshots/dashboard-measures.png)

## What the Heretic chart is and is not

The search scores each trial on Heretic's own prompts: the count of refusals among 100 held-out prompts of its harmful set, and the KL divergence of the next-token distribution from the stock model on 100 prompts of its harmless set. The chart shows those two numbers. The pipeline's own measure of the edit is the gate stage's evaluation of the exported weights on the domain prompts and the tool cases, which appears in the measures table and the gate panel once that stage has run. A trial low on both axes of the chart can still fail the gate.

## Run tracking

`run_pipeline.sh` appends the start and end of each stage, with the exit code, to `runs/<name>/stages.jsonl`. A workflow run, and a call of `run_pipeline.sh` without a single-stage argument, also mark the start and the end of the run. For a run with a start mark the page shows a stage's record only when that stage has ended in this run or was kept from before the run's start stage. Records left in the directory by an earlier run are otherwise hidden, so the page does not present an earlier run's gate or release decision as this run's. Heretic trials are filtered the same way, by the time the abliterate stage started.

A directory with records and no marks, such as one produced before this file existed, is shown in full with every recorded stage as done.

## How the page is built

The page is a React application on the Parallel Works foundation components (`@parallelworks/ui`). Its source is in `dashboard/`. The built bundle is committed in `scripts/dashboard_dist/` (`index.html`, and under `assets/` one script, one stylesheet and two font files), and the server sends those files as they are. The host of a run needs no Node and installs nothing for the page.

After any change under `dashboard/`, build the bundle again with Node 22 and commit the result together with the source:

```
cd dashboard
npm ci
npm run typecheck && npm test
npm run build
```

The build writes `scripts/dashboard_dist/source.sha256`, a hash of the source the bundle came from. `tests/test_dashboard.py` computes the same hash from `dashboard/` and fails when the two differ, so a source change committed without a rebuild fails the unit tests. `npm run check` makes the same comparison. The build also removes the files the bundler writes for parts of the component package that this page never loads, and writes `scripts/dashboard_dist/THIRD-PARTY-LICENSES.txt` from the list of packages in the script.

`npm run dev` serves the source with reloading and reads `state.json` from a dashboard server on port 8765.

The component package supplies the page frame, tables, status marks, tiles, meters, tooltips and the color tokens for light and dark. It has no chart drawing, so the two charts are SVG drawn in `dashboard/src/views/`, on the package's tokens.

### Series colors

The three sets of weights use the package's series colors 5, 2 and 3: blue for stock, orange for abliterated, pink for fine-tuned. The package's first three series colors were not used because its teal and pink are close for a reader with deuteranopia. The chosen colors were checked with a palette validator for every pair of the three, on the panel surface of each mode.

| Mode | Colors (stock, abliterated, fine-tuned) | Surface | Result |
|---|---|---|---|
| Light | `#3b97dc`, `#c77c23`, `#c06eb0` | `#fcfeff` | All checks pass. Smallest color difference under simulated color vision deficiency: 8.3 (pink against blue, protanopia). Contrast against the surface is at least 3:1 for each. |
| Dark | `#498fc8`, `#b77a39`, `#b16fa4` | `#151c25` | Passes with one warning. Pink against blue under protanopia is 6.6, inside the band of 6 to 8 that requires a second encoding. |

Color is never the only encoding on the page: each column of the measures table has a header, every bar has its count and share beside it, and each chart has a table view.

## What the server sends

The server uses the Python standard library, answers `GET` for the page, for the files of its bundle, for `runs.json` (the runs found and the one shown first) and for `state.json` (one run, named with `?run=<id>` or the one shown first), and writes nothing. A bundle file is served only by its plain name under `assets/`. The page loads its script, stylesheet and fonts from the server that sent it and makes no request to any other host; the server's Content-Security-Policy header allows nothing else. The state holds counts, rates, times, check names and the tail of the run log. It holds no prompts and no model answers. Paths under the pipeline directory and the home directory are shortened before they are sent. The server has no login of its own. Through the dashboard workflow it is reached only over the platform session, and started by hand it should stay on the loopback address or behind an SSH forward.
