import { Section, Table, Tooltip } from "@parallelworks/ui";
import { dur, pct } from "../lib/format.ts";
import type { Generation as Run } from "../lib/types.ts";

function total(values: Record<string, number> | undefined): number {
  return Object.values(values ?? {}).reduce((a, b) => a + b, 0);
}

function listed(values: Record<string, number> | undefined): string {
  return Object.entries(values ?? {})
    .sort((a, b) => b[1] - a[1])
    .map(([what, n]) => `${what} ${n}`)
    .join(", ");
}

/** The loop's generation runs: rows asked for, rows kept by kind and rows dropped by reason. */
export function Generation({ runs }: { runs: Run[] }) {
  return (
    <Section
      variant="card"
      collapsible={false}
      title="Generated training rows"
      description="Rows the model wrote for itself under the loop's checks. A row that fails every attempt is dropped, with the reason of its last attempt."
    >
      <Table density="compact" flush caps={false} borderless panel={false}>
        <Table.Header>Generation run</Table.Header>
        <Table.Header className="text-right">Rows</Table.Header>
        <Table.Header className="text-right">Kept</Table.Header>
        <Table.Header>Kept by kind</Table.Header>
        <Table.Header>Dropped by reason</Table.Header>
        <Table.Header className="text-right">Attempts</Table.Header>
        <Table.Header className="text-right">Duration</Table.Header>
        {runs.map((g) => {
          const kept = total(g.kept);
          const options = Object.entries(g.options ?? {})
            .map(([k, v]) => `${k.replace(/_/g, " ")}: ${Array.isArray(v) ? v.join(", ") : String(v)}`)
            .join("; ");
          return (
            <tr key={g.name}>
              <Table.Item wrap className="min-w-48">
                <Tooltip content={options || g.name}>
                  <span>{g.name}</span>
                </Tooltip>
                {g.note && <span className="block text-xs text-(--theme-muted-text-color)">{g.note}</span>}
              </Table.Item>
              <Table.Item className="text-right tabular-nums">{g.rows?.toLocaleString() ?? "–"}</Table.Item>
              <Table.Item className="text-right tabular-nums">
                {kept.toLocaleString()}
                {g.rows ? <span className="ml-2 text-(--theme-muted-text-color)">{pct(kept, g.rows)}</span> : null}
              </Table.Item>
              <Table.Item wrap className="min-w-40 text-(--theme-muted-text-color)">
                {listed(g.kept)}
              </Table.Item>
              <Table.Item wrap className="min-w-56 text-(--theme-muted-text-color)">
                {listed(g.dropped) || "none"}
              </Table.Item>
              <Table.Item className="text-right tabular-nums">{g.attempts ?? "–"}</Table.Item>
              <Table.Item className="text-right tabular-nums">{dur(g.seconds)}</Table.Item>
            </tr>
          );
        })}
      </Table>
    </Section>
  );
}
