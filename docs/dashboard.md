# Run dashboard

`scripts/dashboard.py` serves one read-only web page for one model's run. The ACTIVATE workflow starts it beside the stages and opens a session on it ([activate-workflow.md](activate-workflow.md)). It can also be started by hand in a pipeline directory, during a run or after one:

```
envs/heretic/bin/python -I scripts/dashboard.py configs/<name>.json --port 8765
```

The server binds to the loopback address unless `--host` names another. With `--exit-after-run-end SECONDS` it stops that long after the run ends, which is how the workflow uses it.

## What the page shows

| Panel | Contents | Source |
|---|---|---|
| Tiles | Run state and current stage, elapsed time, Heretic trials done of the total, fine-tune steps done of the total, domain prompts refused by the latest weights, the release decision. The run options in effect are listed beside the model name. | all of the below |
| Stages | One row per stage with its status (pending, running, done, failed, stopped, skipped, or kept from an earlier run), duration and a detail line. A running evaluation shows its section and count. A failed gate or release names the decision behind the exit code. | `runs/<name>/stages.jsonl`, `eval_progress.json` |
| Refusal edit search | One point per completed Heretic trial, with refusals on Heretic's own prompt set against KL divergence from the stock model. The Pareto front is drawn as a line, the exported trial is marked, and trials the gate turned down are marked. The time per trial and the time left are estimated from the trials so far. | Heretic's Optuna journal under `runs/<name>/heretic/checkpoints/`, `abliterate.json` |
| Fine-tune training loss | Mean training loss on answer tokens against the step, with the step rate and the time left. | `finetune_progress.json`, `finetune.json` |
| Measures by weights | One column each for the stock, abliterated and fine-tuned weights: domain refusals in total and by tier, answers opening with a disclaimer, held-back domain prompts refused, adherence cases passed and the count failed for each reason, knowledge questions and reasoning problems correct, tool cases, held-out loss, attack cases and controls under both system messages. A row appears when one of the records holds its measure. | `eval_<label>.json` |
| Gate and release decision | Each check with its value, its limit and whether it passed, and the decision. | `gate.json`, `release.json` |
| GPU memory | Used and total memory and utilization per GPU. | `nvidia-smi` |
| Run log | The last lines of the run's log, with progress bars collapsed. | `logs/pipeline_<name>.log` |

Both charts have a table view with the same values, and a point or a step under the pointer shows its values. The measures table draws one row for each measure in the state and one column for each set of weights, in the order stock, abliterated, fine-tuned, so a measure added to the state appears without a change to the page. A section the state does not carry is left out. The page follows the browser's light or dark setting, or `?theme=light` or `?theme=dark` in the address, and reads the state again every 5 seconds during a run.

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

The server uses the Python standard library, answers `GET` for the page, for the files of its bundle and for `state.json`, and writes nothing. A bundle file is served only by its plain name under `assets/`. The page loads its script, stylesheet and fonts from the server that sent it and makes no request to any other host; the server's Content-Security-Policy header allows nothing else. The state holds counts, rates, times, check names and the tail of the run log. It holds no prompts and no model answers. Paths under the pipeline directory and the home directory are shortened before they are sent. The server has no login of its own. Through the workflow it is reached only over the platform session, and started by hand it should stay on the loopback address or behind an SSH forward.
