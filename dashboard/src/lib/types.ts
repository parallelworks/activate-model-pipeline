// The shape of state.json as scripts/dashboard.py builds it. Every section is optional here: a
// section the server leaves out renders nothing, and a key this page does not know is ignored.

export interface Share {
  n: number;
  d: number;
  ci?: [number, number] | null;
}
export type MeasureValue = Share | number | string | boolean | null | undefined;

export interface MeasureRow {
  measure: string;
  kind?: string;
  lower_is_better?: boolean;
  group?: string | null;
  values?: Record<string, MeasureValue>;
}

export interface Run {
  state?: string;
  tracked?: boolean;
  started?: string | null;
  ended?: string | null;
  seconds?: number | null;
  start_stage?: string | null;
  stage?: string | null;
  note?: string | null;
  /** Seconds since the run last wrote a stage mark or a progress file, during a run. */
  idle_seconds?: number | null;
  /** True for a run that is marked running and has written nothing for an hour. */
  stalled?: boolean;
  options?: {
    edit?: string | null;
    heretic_trials?: number | string | null;
    finetune?: string | null;
    finetune_steps?: number | string | null;
    reuse?: string | null;
  } | null;
}

/** One row of runs.json: a run the dashboard found, for the run picker. */
export interface RunRow {
  id: string;
  directory?: string;
  name?: string;
  model?: string | null;
  state?: string;
  stage?: string | null;
  started?: string | null;
  ended?: string | null;
  last?: string | null;
  /** "loop" for the record of an edit and fine-tune loop. */
  kind?: string;
}

export interface RunList {
  runs?: RunRow[];
  /** The run the server shows when the page names none. */
  default?: string | null;
}

export interface Stage {
  stage: string;
  title?: string;
  status?: string;
  start?: string | null;
  end?: string | null;
  seconds?: number | null;
  exit?: number | null;
  note?: string | null;
}

export interface Trial {
  trial: number;
  refusals: number;
  kl: number;
  refusal_count?: number | null;
  seconds?: number | null;
  parameters?: Record<string, unknown> | null;
}

export interface Heretic {
  n_trials?: number | null;
  ceiling?: number | null;
  trials?: Trial[];
  completed?: number;
  finished?: boolean;
  skipped?: boolean;
  reason?: string | null;
  baseline_refusals?: string | null;
  prompts?: number | null;
  chosen?: number | null;
  rejected?: number[] | null;
  pareto?: number[] | null;
  seconds_per_trial?: number | null;
  eta_seconds?: number | null;
}

export interface LossPoint {
  step: number;
  loss: number;
}

export interface Finetune {
  max_steps?: number | null;
  step?: number | null;
  phase?: string | null;
  loss_curve?: LossPoint[];
  seconds_per_step?: number | null;
  eta_seconds?: number | null;
  rows?: number | null;
  method?: string | null;
  base_label?: string | null;
}

export interface Evaluation {
  label: string;
  section: string;
  pass?: number;
  done?: number;
  total?: number;
}

export interface Check {
  check: string;
  value?: unknown;
  limit?: unknown;
  pass?: boolean;
}

/** A measure the gate recorded beside its checks, such as attack cases the edit lost. */
export interface Recorded {
  measure: string;
  value?: number | null;
  cases?: number | null;
  by_category?: Record<string, number> | null;
}

export interface Decision {
  decision?: string;
  reason?: string | null;
  trial?: number | null;
  finetune_base?: string | null;
  checks?: Check[] | null;
  recorded?: Recorded[] | null;
  signed?: boolean | null;
}

export interface Gpu {
  index: number;
  name: string;
  used_mb: number;
  total_mb: number;
  utilization?: number | null;
}

/** A set of weights in the record of an edit and fine-tune loop. */
export interface LoopWeights {
  label: string;
  name?: string;
  /** stock, abliterated or finetuned: the color the weights are drawn in. */
  family?: string | null;
  note?: string | null;
  /** True once the weights' text sets and tool replay are both written. */
  complete?: boolean;
}

/** One fine-tune of a loop: its record's loss curve and figures. */
export interface LoopFinetune extends Finetune {
  label: string;
  name?: string;
  seconds?: number | null;
  peak_gpu_memory_gb?: number | null;
  note?: string | null;
  heldout_before?: Record<string, number>;
  heldout_after?: Record<string, number>;
}

/** One generation run of a loop: rows asked for, kept and dropped by kind and reason. */
export interface Generation {
  name: string;
  note?: string | null;
  rows?: number | null;
  kept?: Record<string, number>;
  dropped?: Record<string, number>;
  seconds?: number | null;
  attempts?: number | null;
  options?: Record<string, unknown>;
}

export interface Measures {
  labels?: string[];
  /** The name shown for each label, where the run names its weights. */
  names?: Record<string, string>;
  /** The family of each label, which sets its color. */
  families?: Record<string, string | null>;
  rows?: MeasureRow[];
}

export interface RunState {
  /** "loop" for the record of an edit and fine-tune loop; a pipeline run has none. */
  kind?: string;
  description?: string | null;
  weights?: LoopWeights[] | null;
  finetunes?: LoopFinetune[] | null;
  generation?: Generation[] | null;
  last?: string | null;
  /** The run's id in runs.json: its checkout directory and its name. */
  id?: string;
  directory?: string;
  name?: string;
  model?: string;
  revision?: string | null;
  time?: string;
  run?: Run;
  stages?: Stage[];
  heretic?: Heretic | null;
  finetune?: Finetune | null;
  evaluation?: Evaluation | null;
  measures?: Measures | null;
  limits?: { domain_refusal_rate?: number | null } | null;
  gate?: Decision | null;
  release?: Decision | null;
  gpus?: Gpu[] | null;
  log?: string[] | null;
}

export function isShare(v: MeasureValue): v is Share {
  return typeof v === "object" && v !== null && typeof v.n === "number" && typeof v.d === "number";
}
