import { StatTile, StatTileGroup } from "@parallelworks/ui";
import type { ReactNode } from "react";
import { clock, dur, num, runLabel, weightsName } from "../lib/format.ts";
import { isShare, type RunState, type Share } from "../lib/types.ts";
import { StatusIcon } from "./shared.tsx";

/** A tile's label with a second, quieter line under it, since the tile has no detail line of its own. */
function Label({ name, detail }: { name: string; detail?: ReactNode }) {
  return (
    <>
      <span className="block font-medium text-(--theme-app)">{name}</span>
      {detail ? <span className="block text-xs leading-4">{detail}</span> : null}
    </>
  );
}

/** The six figures at the top of the page: run, elapsed time, trials, steps, domain refusals, release. */
export function Tiles({ state: s }: { state: RunState }) {
  const run = s.run ?? {};
  const [kind, label] = runLabel(run);
  const stage = s.stages?.find((x) => x.stage === run.stage);
  const h = s.heretic ?? {};
  const f = s.finetune ?? {};

  const runDetail = run.state === "running" ? (stage?.title ?? "between stages") : run.note || (stage?.title ?? "");

  let trialsDetail = "";
  if (h.skipped) trialsDetail = "no edit made";
  else if (h.chosen) trialsDetail = `trial ${h.chosen} exported`;
  else if (h.eta_seconds != null && h.completed)
    trialsDetail = `about ${dur(h.eta_seconds)} left, ${num(h.seconds_per_trial)} s per trial`;
  const completed = h.completed ?? 0;

  const curve = f.loss_curve ?? [];
  const lastLoss = curve.length ? curve[curve.length - 1]!.loss : null;
  let stepsDetail = "";
  if (f.phase === "training" && f.eta_seconds != null)
    stepsDetail = `about ${dur(f.eta_seconds)} left` + (lastLoss !== null ? `, loss ${lastLoss}` : "");
  else if (f.phase === "loading") stepsDetail = "loading the model";
  else if (f.phase === "merging") stepsDetail = "saving the adapter and merging";
  else if (f.phase === "done" && lastLoss !== null) stepsDetail = `final logged loss ${lastLoss}`;
  const step = f.step || 0;

  const row = s.measures?.rows?.find((r) => r.measure === "Domain prompts refused");
  const measured = (s.measures?.labels ?? []).flatMap((name) => {
    const value = row?.values?.[name];
    return isShare(value) ? [[name, value] as [string, Share]] : [];
  });
  const first = measured[0]?.[1];
  const last = measured[measured.length - 1]?.[1];
  // One denominator reads once, after both counts; two that differ each stay beside their count.
  const sameTotal = first && last && first.d === last.d;
  const refused = !first || !last
    ? { value: "–" as ReactNode, suffix: undefined as ReactNode, spoken: "no evaluation yet" }
    : measured.length === 1
      ? { value: first.n, suffix: `/ ${first.d}`, spoken: `${first.n} of ${first.d}` }
      : sameTotal
        ? { value: `${first.n} → ${last.n}`, suffix: `/ ${last.d}`, spoken: `${first.n} of ${first.d}, then ${last.n} of ${last.d}` }
        : {
            value: `${first.n}/${first.d} → ${last.n}/${last.d}`,
            suffix: undefined,
            spoken: `${first.n} of ${first.d}, then ${last.n} of ${last.d}`,
          };
  const refusedDetail = measured.length
    ? measured.map(([name]) => weightsName(name).toLowerCase()).join(" → ")
    : "no evaluation yet";

  const release = s.release;
  const checks = release?.checks ?? [];
  const failed = checks.filter((c) => !c.pass).length;
  const decision = release?.decision ?? "";

  return (
    <StatTileGroup>
      <StatTile
        value={label}
        label={<Label name="Run" detail={runDetail} />}
        lamp={kind === "kept" ? undefined : { icon: <StatusIcon kind={kind} label={label} /> }}
        spoken={`Run: ${label}${runDetail ? `, ${runDetail}` : ""}`}
      />
      <StatTile
        value={run.seconds == null ? "–" : dur(run.seconds)}
        label={<Label name="Elapsed" detail={run.started ? `started ${clock(run.started)}` : ""} />}
      />
      <StatTile
        value={h.skipped ? "Skipped" : completed}
        suffix={h.skipped ? undefined : `/ ${h.n_trials ?? "?"}`}
        label={<Label name="Heretic trials" detail={trialsDetail} />}
        bar={
          !h.skipped && h.n_trials
            ? { value: completed, max: h.n_trials, tone: "info", "aria-label": `${completed} of ${h.n_trials} trials complete` }
            : undefined
        }
      />
      <StatTile
        value={step}
        suffix={`/ ${f.max_steps ?? "?"}`}
        label={<Label name="Fine-tune steps" detail={stepsDetail} />}
        bar={
          f.max_steps
            ? { value: step, max: f.max_steps, tone: "info", "aria-label": `${step} of ${f.max_steps} steps done` }
            : undefined
        }
      />
      <StatTile
        value={refused.value}
        suffix={refused.suffix}
        label={<Label name="Domain prompts refused" detail={refusedDetail} />}
        spoken={`Domain prompts refused: ${refused.spoken}`}
      />
      <StatTile
        value={release ? decision : "–"}
        label={
          <Label
            name="Release"
            detail={
              !release
                ? "not decided"
                : failed
                  ? `${failed} of ${checks.length} checks failed`
                  : `${checks.length} checks passed`
            }
          />
        }
        lamp={release ? { icon: <StatusIcon kind={decision === "ACCEPT" ? "done" : "failed"} label={decision} /> } : undefined}
      />
    </StatTileGroup>
  );
}
