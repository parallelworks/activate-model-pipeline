import { Select, Tag } from "@parallelworks/ui";
import { runLine } from "../lib/format.ts";
import type { RunRow } from "../lib/types.ts";
import type { Polled } from "../useRunState.ts";

/** The run's name, its model and revision, the run options in effect, and when the page last read
 *  the state. With more than one run to show, the name is a picker of the runs. */
export function Header({
  state: s,
  answering,
  read,
  runs,
  run,
  onChoose,
}: Polled & {
  runs: RunRow[];
  /** The id of the run on the page. */
  run: string | null;
  onChoose: (run: string) => void;
}) {
  const options = s?.run?.options ?? {};
  const chips: [string, unknown][] = [
    ["refusal edit", options.edit],
    ["Heretic trials", options.heretic_trials],
    ["fine-tune", options.finetune],
    ["fine-tune steps", options.finetune_steps],
    ["kept from an earlier run", options.reuse],
  ];
  const shown = chips.filter(([, value]) => value !== null && value !== undefined && value !== "");
  const model = [s?.model, s?.revision && `revision ${s.revision}`].filter(Boolean).join(", ");
  const time = read?.toLocaleTimeString() ?? "";
  const updated = answering
    ? time && `updated ${time}`
    : time
      ? `last updated ${time}, the dashboard is not answering`
      : "the dashboard is not answering";
  const pick = runs.length > 1;
  return (
    <header className="flex flex-wrap items-center gap-x-4 gap-y-2">
      <h1 className="m-0 text-xl font-semibold tracking-tight text-(--theme-app)">
        {pick || !s?.name ? "Model pipeline run" : `${s.kind === "loop" ? "Edit and fine-tune loop" : "Model pipeline run"}: ${s.name}`}
      </h1>
      {pick && (
        <Select
          aria-label="Run shown"
          size="sm"
          width="content"
          items={runs.map((r) => ({ value: r.id, label: r.name ?? r.id, description: runLine(r) }))}
          value={run}
          onValueChange={(picked) => picked && onChoose(picked)}
          placeholder="Choose a run"
        />
      )}
      {model && <span className="text-sm break-all text-(--theme-muted-text-color)">{model}</span>}
      {shown.length > 0 && (
        <span className="flex flex-wrap gap-1.5">
          {shown.map(([name, value]) => (
            <Tag key={name}>{`${name}: ${String(value)}`}</Tag>
          ))}
        </span>
      )}
      <span
        role="status"
        className={`ml-auto text-xs ${answering ? "text-(--theme-muted-text-color)" : "font-medium text-(--theme-error-text)"}`}
      >
        {updated}
      </span>
    </header>
  );
}
