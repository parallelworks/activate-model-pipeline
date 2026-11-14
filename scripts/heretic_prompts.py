"""Pinned prompt datasets for the Heretic search.

Heretic reads prompts for four purposes: the bad and good prompts that define the edit, the prompts
its refusal score is counted on, and the prompts its KL divergence is measured on. It also reads
prompts to find a common response prefix and, when asked to find a batch size, to test batches. By
default it loads these from the Hub at whatever revision is current.

When the config's heretic block has `prompt_datasets` and `prompts`, intake downloads the named
files at a pinned revision and hashes them, and the abliterate stage hands Heretic the local
directories through a config file, with the Hub client switched to offline mode. The search then
reads only files whose hashes are in the intake record.

  prompt_datasets  key -> {"repo_id", "revision", "files"}
  prompts          Heretic setting -> {"dataset": key, "split", "column"}, or a list of those

A setting with dots (`scorer.KeywordRate.prompts`) is a plugin setting and is stored by Heretic in
the study checkpoint, where the stage reads it back after the search. A setting without dots is a
top-level Heretic setting, which Heretic does not store.

The module uses the standard library only and does not import Heretic.
"""
import json
from pathlib import Path

SPEC_KEYS = ("split", "column")


def dataset_dir(root, d: dict) -> Path:
    """Where intake puts the files of one dataset. The same rule as 01_intake.dataset_files."""
    return Path(root) / "data" / "raw" / d["repo_id"].split("/")[1]


def config_problems(h: dict) -> list:
    """Problems in the heretic block's prompt settings. An empty list means they are usable."""
    sets, prompts = h.get("prompt_datasets"), h.get("prompts")
    if not sets and not prompts:
        return []
    if not sets or not prompts:
        return ["heretic.prompt_datasets and heretic.prompts must be given together"]
    out = []
    for key, d in sets.items():
        rev = d.get("revision", "")
        if len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev):
            out.append(f"prompt dataset '{key}': revision must be a full commit hash")
        if not d.get("files"):
            out.append(f"prompt dataset '{key}': no files listed")
    for setting, spec in prompts.items():
        for s in spec if isinstance(spec, list) else [spec]:
            if s.get("dataset") not in sets:
                out.append(f"{setting}: dataset '{s.get('dataset')}' is not a key of heretic.prompt_datasets")
            out += [f"{setting}: '{k}' is required" for k in SPEC_KEYS if not s.get(k)]
    return out


def resolved(h: dict, root) -> dict:
    """The prompts block with every dataset key replaced by the absolute local directory."""
    def one(s):
        return {"dataset": str(dataset_dir(root, h["prompt_datasets"][s["dataset"]]).resolve()),
                "split": s["split"], "column": s["column"]}
    return {k: [one(s) for s in v] if isinstance(v, list) else one(v) for k, v in h["prompts"].items()}


def toml_text(specs: dict) -> str:
    """A Heretic config file that sets each prompt setting. Every entry is a table, so order is free."""
    def body(s):
        return "".join(f"{k} = {json.dumps(v)}\n" for k, v in s.items())
    parts = ["# Written by the abliterate stage from the pipeline config. Do not edit.\n"]
    for setting, spec in specs.items():
        if isinstance(spec, list):
            parts += [f"[[{setting}]]\n{body(s)}" for s in spec]
        else:
            parts.append(f"[{setting}]\n{body(spec)}")
    return "\n".join(parts)


def file_problems(h: dict, intake: dict, root, sha256) -> list:
    """Compare the prompt files on disk with the hashes intake recorded. `sha256` hashes one path."""
    recorded = {(r["repo_id"], r["revision"], r["file"]): r["sha256"] for r in intake.get("heretic_prompt_datasets", [])}
    out = []
    for key, d in h["prompt_datasets"].items():
        for fn in d["files"]:
            want = recorded.get((d["repo_id"], d["revision"], fn))
            path = dataset_dir(root, d) / fn
            if want is None:
                out.append(f"{key}/{fn}: not in the intake record at revision {d['revision'][:12]}; run intake")
            elif not path.exists():
                out.append(f"{key}/{fn}: missing on disk; run intake")
            elif sha256(path) != want:
                out.append(f"{key}/{fn}: differs from the hash in the intake record")
    return out


def stored_specs(settings) -> dict:
    """Every dataset specification in Heretic's stored settings, keyed by its setting path."""
    found = {}

    def walk(o, path):
        if isinstance(o, dict):
            if "dataset" in o:
                found[path] = {k: o.get(k) for k in ("dataset", "commit", "split", "column")}
            else:
                for k, v in o.items():
                    walk(v, f"{path}.{k}" if path else k)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]")
    walk(settings, "")
    return found


def stored_problems(stored: dict, specs: dict) -> list:
    """Check the plugin prompt settings Heretic stored against the ones it was given.

    Only settings with a dot are compared, since Heretic stores no others. A dataset specification in
    the study that the config does not cover is a problem too: Heretic would have loaded it from the Hub."""
    out = []
    plugin = {k: v for k, v in specs.items() if "." in k and not isinstance(v, list)}
    for setting, want in plugin.items():
        got = stored.get(setting)
        if got is None:
            out.append(f"{setting}: not in the study's stored settings")
        elif any(got.get(k) != want[k] for k in ("dataset", "split", "column")):
            out.append(f"{setting}: the study used {got}, the config gives {want}")
    out += [f"{setting}: used by the search and not covered by heretic.prompts" for setting in stored if setting not in plugin]
    return out
