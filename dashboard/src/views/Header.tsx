import { Tag } from "@parallelworks/ui";
import type { Polled } from "../useRunState.ts";

/** The run's name, its model and revision, the run options in effect, and when the page last read the state. */
export function Header({ state: s, answering, read }: Polled) {
  const options = s?.run?.options ?? {};
  const chips: [string, unknown][] = [
    ["refusal edit", options.edit],
    ["Heretic trials", options.heretic_trials],
    ["fine-tune", options.finetune],
    ["fine-tune steps", options.finetune_steps],
  ];
  const shown = chips.filter(([, value]) => value !== null && value !== undefined && value !== "");
  const model = [s?.model, s?.revision && `revision ${s.revision}`].filter(Boolean).join(", ");
  const time = read?.toLocaleTimeString() ?? "";
  const updated = answering
    ? time && `updated ${time}`
    : time
      ? `last updated ${time}, the dashboard is not answering`
      : "the dashboard is not answering";
  return (
    <header className="flex flex-wrap items-baseline gap-x-4 gap-y-2">
      <h1 className="m-0 text-xl font-semibold tracking-tight text-(--theme-app)">
        {s?.name ? `Model pipeline run: ${s.name}` : "Model pipeline run"}
      </h1>
      {model && <span className="text-sm break-all text-(--theme-muted-text-color)">{model}</span>}
      {shown.length > 0 && (
        <span className="flex flex-wrap gap-1.5 self-center">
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
