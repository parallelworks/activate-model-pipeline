// How the page words durations, shares, numbers and the line beside a running stage.
import type { Run, RunList, RunRow, RunState, Stage } from "./types.ts";

/** A duration in the two largest units that apply, such as "1 h 05 min" or "42 s". */
export function dur(s: number | null | undefined): string {
  if (s === null || s === undefined) return "";
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h) return `${h} h ${String(m).padStart(2, "0")} min`;
  if (m) return `${m} min ${String(r).padStart(2, "0")} s`;
  return `${r} s`;
}

export function pct(n: number, d: number): string {
  return d ? `${Math.round((100 * n) / d)}%` : "";
}

export function clock(t: string | null | undefined): string {
  return t ? new Date(t).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "";
}

/** A number in three significant figures at most, with no trailing zeros. */
export function num(v: unknown): string {
  if (typeof v !== "number") return String(v);
  if (Number.isInteger(v)) return String(v);
  return String(Math.abs(v) >= 100 ? +v.toFixed(1) : Math.abs(v) >= 1 ? +v.toFixed(2) : +v.toPrecision(3));
}

/** A value in a decision's check table: a long string is cut, a flag reads yes or no. */
export function short(v: unknown): string {
  if (v === null || v === undefined) return "";
  if (typeof v === "string") return v.length > 12 ? v.slice(0, 12) : v;
  if (typeof v === "boolean") return v ? "yes" : "no";
  return num(v);
}

/** A day and a time, such as "14 Nov, 02:10", for a run that may have ended days ago. */
export function day(t: string | null | undefined): string {
  if (!t) return "";
  const date = new Date(t).toLocaleDateString([], { day: "numeric", month: "short" });
  return `${date}, ${clock(t)}`;
}

/** The line under a run's name in the run picker: its checkout directory and where the run stands. */
export function runLine(row: RunRow): string {
  const at = day(row.ended ?? row.last);
  const stands: Record<string, string> = {
    running: row.stage ? `running, stage ${row.stage}` : "running",
    stalled: "marked running, no activity for over an hour",
    finished: at ? `finished ${at}` : "finished",
    failed: at ? `stopped ${at}` : "stopped",
    "not started": at ? `no run mark, last record ${at}` : "not started",
  };
  const state = row.state ?? "not started";
  return [row.directory, stands[state] ?? state].filter(Boolean).join(": ");
}

/** The run the page shows: the one its address names when the server lists it, else the server's choice. */
export function shownRun(chosen: string | null, list: RunList | null): string | null {
  if (!chosen || !list) return chosen;
  return (list.runs ?? []).some((r) => r.id === chosen) ? chosen : null;
}

export type StatusKind = "pending" | "running" | "done" | "failed" | "stopped" | "skipped" | "kept";

/** The run's state as a status kind and the word shown for it. */
export function runLabel(run: Run | undefined): [StatusKind, string] {
  const known: Record<string, [StatusKind, string]> = {
    running: ["running", "Running"],
    finished: ["done", "Finished"],
    failed: ["failed", "Stopped"],
    "not started": ["pending", "Not started"],
  };
  const state = run?.state ?? "not started";
  return known[state] ?? ["pending", state];
}

const EVALUATION_SETS: Record<string, string> = {
  refusal: "domain prompts",
  tools: "tool cases",
  heldout: "held-out loss",
  safety: "safety cases",
  canaries: "canaries",
};

/** The detail line of a stage: its recorded note, or what a running stage is doing now. */
export function liveNote(s: RunState, st: Stage): string {
  if (st.status !== "running") return st.note ?? "";
  if (st.stage === "abliterate" && s.heretic) {
    const h = s.heretic;
    return h.finished ? "exporting the chosen trial" : `trial ${h.completed ?? 0} of ${h.n_trials ?? "?"} complete`;
  }
  if (st.stage === "finetune" && s.finetune) {
    const f = s.finetune;
    if (f.phase === "training") return `step ${f.step ?? 0} of ${f.max_steps ?? "?"}`;
    return f.phase === "merging" ? "saving the adapter and merging" : "loading the model";
  }
  if (s.evaluation) {
    const e = s.evaluation;
    const pass = (e.pass ?? 0) > 1 ? `, pass ${e.pass}` : "";
    const progress = e.total ? `: ${e.done ?? 0} of ${e.total} generated` : "";
    return `${e.label} weights, ${EVALUATION_SETS[e.section] ?? e.section}${progress}${pass}`;
  }
  return st.note ?? "";
}

const WEIGHTS: Record<string, string> = { stock: "Stock", abliterated: "Abliterated", finetuned: "Fine-tuned" };

/** The name shown for a set of weights: the run's own name for it, else the page's, else the label. */
export function weightsName(label: string, names?: Record<string, string> | null): string {
  return names?.[label] ?? WEIGHTS[label] ?? label;
}
