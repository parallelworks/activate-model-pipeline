import { Meter, Section, Table } from "@parallelworks/ui";
import { dur, liveNote, type StatusKind } from "../lib/format.ts";
import type { RunState } from "../lib/types.ts";
import { Status } from "./shared.tsx";

const NAMES: Record<StatusKind, string> = {
  done: "Done",
  running: "Running",
  failed: "Failed",
  stopped: "Stopped",
  pending: "Pending",
  skipped: "Skipped",
  kept: "Kept",
};

function isKind(status: string): status is StatusKind {
  return status in NAMES;
}

/** One row per stage: its status, how long it took beside the longest stage, and its detail line. */
export function Stages({ state: s }: { state: RunState }) {
  const stages = s.stages ?? [];
  const longest = Math.max(1, ...stages.map((x) => x.seconds || 0));
  const start = s.run?.start_stage;
  return (
    <Section
      variant="card"
      collapsible={false}
      title="Stages"
      description={start && start !== "intake" ? `This run started at the ${start} stage.` : undefined}
    >
      <Table density="compact" flush caps={false} borderless panel={false} columns={[s.kind === "loop" ? "17rem" : "9rem", "8rem", "7rem", "6.5rem", undefined]}>
        <Table.Header>Stage</Table.Header>
        <Table.Header>Status</Table.Header>
        <Table.Header colSpan={2}>Duration</Table.Header>
        <Table.Header>Detail</Table.Header>
        {stages.map((st) => {
          const status = st.status ?? "pending";
          return (
            <tr key={st.stage}>
              <Table.Item>{st.title ?? st.stage}</Table.Item>
              <Table.Item>
                {isKind(status) ? <Status kind={status}>{NAMES[status]}</Status> : <Status kind="pending">{status}</Status>}
              </Table.Item>
              <Table.Item>
                {st.seconds ? (
                  <Meter
                    value={st.seconds}
                    max={longest}
                    minFill={1}
                    tone={status === "running" ? "info" : "muted"}
                    showValue="none"
                    aria-label={`${st.title ?? st.stage}: ${dur(st.seconds)}`}
                  />
                ) : null}
              </Table.Item>
              <Table.Item className="text-right tabular-nums">{dur(st.seconds)}</Table.Item>
              <Table.Item wrap className="min-w-40 text-(--theme-muted-text-color)">
                {liveNote(s, st)}
              </Table.Item>
            </tr>
          );
        })}
      </Table>
    </Section>
  );
}
