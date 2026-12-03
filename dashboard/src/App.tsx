import { Callout, EmptyState } from "@parallelworks/ui";
import { useEffect } from "react";
import { dur, shownRun } from "./lib/format.ts";
import { useChosenRun, useRuns, useRunState } from "./useRunState.ts";
import { Decision, GATE_KINDS, RELEASE_KINDS } from "./views/Decision.tsx";
import { FinetuneLoss } from "./views/FinetuneLoss.tsx";
import { Generation } from "./views/Generation.tsx";
import { Gpus } from "./views/Gpus.tsx";
import { Header } from "./views/Header.tsx";
import { HereticSearch } from "./views/HereticSearch.tsx";
import { LoopTiles } from "./views/LoopTiles.tsx";
import { Measures } from "./views/Measures.tsx";
import { RunLog } from "./views/RunLog.tsx";
import { Stages } from "./views/Stages.tsx";
import { Tiles } from "./views/Tiles.tsx";

/** The run dashboard: one page for one run at a time, read from state.json beside it, with a
 *  picker when runs.json lists more than one run. A section the state leaves out is not drawn, and
 *  a key this page does not know is ignored. */
export function App() {
  const list = useRuns();
  const [chosen, choose] = useChosenRun();
  const run = shownRun(chosen, list);
  const polled = useRunState(run);
  const s = polled.state;
  useEffect(() => {
    if (s?.name) document.title = `Model pipeline run: ${s.name}`;
  }, [s?.name]);
  return (
    <main className="mx-auto flex max-w-[1400px] flex-col gap-4 px-4 py-5 sm:px-6">
      <Header {...polled} runs={list?.runs ?? []} run={run ?? s?.id ?? null} onChoose={choose} />
      {!s ? (
        <EmptyState
          variant="plain"
          title={polled.answering ? "Reading the run state" : "The dashboard is not answering"}
          description={polled.answering ? undefined : "The page asks again every few seconds."}
        />
      ) : s.kind === "loop" ? (
        <>
          {s.description && <p className="m-0 max-w-[90ch] text-sm text-(--theme-muted-text-color)">{s.description}</p>}
          <LoopTiles state={s} />
          {s.stages && <Stages state={s} />}
          {s.measures && <Measures state={s} />}
          {(s.finetunes ?? []).length > 0 && (
            <div className="grid grid-cols-1 gap-4 min-[1000px]:grid-cols-2">
              {(s.finetunes ?? []).map((f) => (
                <FinetuneLoss key={f.label} finetune={f} title={f.name ?? f.label} names={s.measures?.names} small />
              ))}
            </div>
          )}
          {(s.generation ?? []).length > 0 && <Generation runs={s.generation ?? []} />}
        </>
      ) : (
        <>
          {s.run?.stalled && (
            <Callout tone="warning" title="This run is marked running and has stopped writing">
              Its last stage mark or progress file is {dur(s.run.idle_seconds)} old. The process may have ended without
              marking the stage, as it does when its workflow run is cancelled or the machine restarts.
            </Callout>
          )}
          <Tiles state={s} />
          {s.stages && <Stages state={s} />}
          {(s.heretic || s.finetune) && (
            <div className="grid grid-cols-1 gap-4 min-[1000px]:grid-cols-2">
              {s.heretic && <HereticSearch heretic={s.heretic} gate={s.gate} />}
              {s.finetune && <FinetuneLoss finetune={s.finetune} />}
            </div>
          )}
          {s.measures && <Measures state={s} />}
          <div className="grid grid-cols-1 gap-4 min-[1000px]:grid-cols-2">
            <Decision title="Gate" record={s.gate} kinds={GATE_KINDS} />
            <Decision title="Release decision" record={s.release} kinds={RELEASE_KINDS} signing />
          </div>
          <div className="grid grid-cols-1 gap-4 min-[1000px]:grid-cols-2">
            <Gpus gpus={s.gpus ?? []} />
            <RunLog lines={s.log ?? []} />
          </div>
        </>
      )}
    </main>
  );
}
