import { EmptyState } from "@parallelworks/ui";
import { useEffect } from "react";
import { useRunState } from "./useRunState.ts";
import { Decision, GATE_KINDS, RELEASE_KINDS } from "./views/Decision.tsx";
import { FinetuneLoss } from "./views/FinetuneLoss.tsx";
import { Gpus } from "./views/Gpus.tsx";
import { Header } from "./views/Header.tsx";
import { HereticSearch } from "./views/HereticSearch.tsx";
import { Measures } from "./views/Measures.tsx";
import { RunLog } from "./views/RunLog.tsx";
import { Stages } from "./views/Stages.tsx";
import { Tiles } from "./views/Tiles.tsx";

/** The run dashboard: one page for one model's run, read from state.json beside it. A section the
 *  state leaves out is not drawn, and a key this page does not know is ignored. */
export function App() {
  const polled = useRunState();
  const s = polled.state;
  useEffect(() => {
    if (s?.name) document.title = `Model pipeline run: ${s.name}`;
  }, [s?.name]);
  return (
    <main className="mx-auto flex max-w-[1400px] flex-col gap-4 px-4 py-5 sm:px-6">
      <Header {...polled} />
      {!s ? (
        <EmptyState
          variant="plain"
          title={polled.answering ? "Reading the run state" : "The dashboard is not answering"}
          description={polled.answering ? undefined : "The page asks again every few seconds."}
        />
      ) : (
        <>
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
