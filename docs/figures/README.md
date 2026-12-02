# Figures

The diagrams and charts in the documentation are SVG files built from sources in this directory, so they can be reviewed as text, rebuilt without a network and read in an offline copy of the repository.

| Source | Figure | Used in |
|---|---|---|
| `pipeline.dot` | `pipeline.svg` | `README.md`, `docs/stages.md` |
| `serving.dot` | `serving.svg` | `docs/serving.md` |
| `handoff.dot` | `handoff.svg` | `docs/handoff-kit.md` |
| `kit-checks.dot` | `kit-checks.svg` | `docs/handoff-kit.md` |
| `charts.json` | `search-time-by-model.svg`, `stage-time-gemma-4-31b.svg`, `measures-gemma-4-31b.svg`, `kit-steps-gemma-4-e4b.svg`, `stage-time-image-gemma-4-e4b.svg` | `README.md`, `docs/performance.md` |

Rebuild every figure with:

```
python3 docs/figures/build.py
```

`build.py` uses the Python standard library and the Graphviz `dot` command. It renders each `.dot` file and draws each entry of `charts.json` as a bar chart. The numbers in `charts.json` are copied from the results pages under `docs/results/` and from `docs/performance.md`, and each chart has a table with the same values on the page that shows it.
