import { StatTile, StatTileGroup } from "@parallelworks/ui";
import type { ReactNode } from "react";
import { clock, day, dur, runLabel, weightsName } from "../lib/format.ts";
import { isShare, type RunState } from "../lib/types.ts";
import { StatusIcon } from "./shared.tsx";

function Label({ name, detail }: { name: string; detail?: ReactNode }) {
  return (
    <>
      <span className="block font-medium text-(--theme-app)">{name}</span>
      {detail ? <span className="block text-xs leading-4">{detail}</span> : null}
    </>
  );
}

function sum(values: Record<string, number> | undefined): number {
  return Object.values(values ?? {}).reduce((a, b) => a + b, 0);
}

/** The figures at the top of a loop's page: where the loop stands, the weights measured, the
 *  fine-tunes and their time, the generated rows kept, domain refusals first and last, and the last record. */
export function LoopTiles({ state: s }: { state: RunState }) {
  const run = s.run ?? {};
  const [kind, label] = runLabel(run);
  const stage = s.stages?.find((x) => x.stage === run.stage);
  const steps = s.stages ?? [];
  const done = steps.filter((x) => x.status === "done").length;

  const weights = s.weights ?? [];
  const complete = weights.filter((w) => w.complete).length;
  const waiting = weights.filter((w) => !w.complete).map((w) => w.name ?? w.label);

  const finetunes = s.finetunes ?? [];
  const trained = finetunes.filter((f) => f.phase === "done");
  const seconds = trained.reduce((a, f) => a + (f.seconds ?? 0), 0);

  const generation = (s.generation ?? []).filter((g) => !g.note);
  const kept = generation.reduce((a, g) => a + sum(g.kept), 0);
  const asked = generation.reduce((a, g) => a + (g.rows ?? 0), 0);

  const names = s.measures?.names;
  const row = s.measures?.rows?.find((r) => r.measure === "Domain prompts refused");
  const measured = (s.measures?.labels ?? []).filter((l) => isShare(row?.values?.[l]));
  const first = measured[0];
  const last = measured[measured.length - 1];
  const a = first ? row?.values?.[first] : undefined;
  const b = last ? row?.values?.[last] : undefined;

  return (
    <StatTileGroup>
      <StatTile
        value={label}
        label={<Label name="Loop" detail={stage ? `next: ${stage.title ?? stage.stage}` : `${done} of ${steps.length} steps`} />}
        lamp={{ icon: <StatusIcon kind={kind} label={label} /> }}
        spoken={`Loop: ${label}${stage ? `, next step ${stage.title ?? stage.stage}` : ""}`}
      />
      <StatTile
        value={done}
        suffix={`/ ${steps.length}`}
        label={<Label name="Steps done" detail={stage ? `${steps.length - done} left` : "every step done"} />}
        bar={steps.length ? { value: done, max: steps.length, tone: "info", "aria-label": `${done} of ${steps.length} steps done` } : undefined}
      />
      <StatTile
        value={complete}
        suffix={`/ ${weights.length}`}
        label={<Label name="Weights measured" detail={waiting.length ? `waiting: ${waiting.join(", ")}` : "every set measured"} />}
      />
      <StatTile
        value={trained.length}
        suffix={`/ ${finetunes.length}`}
        label={<Label name="Fine-tunes" detail={seconds ? `${dur(seconds)} of training` : ""} />}
      />
      <StatTile
        value={kept.toLocaleString()}
        suffix={asked ? `/ ${asked.toLocaleString()}` : undefined}
        label={<Label name="Generated rows kept" detail={`${generation.length} generation runs trained on`} />}
      />
      <StatTile
        value={isShare(a) && isShare(b) ? `${a.n} → ${b.n}` : "–"}
        suffix={isShare(b) ? `/ ${b.d}` : undefined}
        label={
          <Label
            name="Domain prompts refused"
            detail={first && last ? `${weightsName(first, names).toLowerCase()} → ${weightsName(last, names).toLowerCase()}` : "no evaluation yet"}
          />
        }
      />
      <StatTile
        value={s.last ? new Date(s.last).toLocaleDateString([], { day: "numeric", month: "short" }) : "–"}
        label={<Label name="Last record" detail={s.last ? `${clock(s.last)}, newest evaluation file` : "no evaluation yet"} />}
        spoken={`Last record: ${s.last ? day(s.last) : "none"}`}
      />
    </StatTileGroup>
  );
}
