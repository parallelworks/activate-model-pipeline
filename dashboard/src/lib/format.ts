// How the page words durations, shares, numbers and the line beside a running stage.
import type { Run, RunState, Stage } from "./types.ts";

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
  return "";
}

const WEIGHTS: Record<string, string> = { stock: "Stock", abliterated: "Abliterated", finetuned: "Fine-tuned" };

/** The name shown for a set of weights; a label this page does not know shows as sent. */
export function weightsName(label: string): string {
  return WEIGHTS[label] ?? label;
}
