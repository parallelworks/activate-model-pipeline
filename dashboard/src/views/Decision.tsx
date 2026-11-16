import { Section, Table } from "@parallelworks/ui";
import { short, type StatusKind } from "../lib/format.ts";
import type { Decision as Record_ } from "../lib/types.ts";
import { Status } from "./shared.tsx";

export const GATE_KINDS: Record<string, StatusKind> = { GO: "done", "NO-GO": "failed", "NOT-REQUIRED": "done", "EDIT-OFF": "skipped" };
export const RELEASE_KINDS: Record<string, StatusKind> = { ACCEPT: "done", REJECT: "failed" };

/** A decision of the gate or of the release stage: the decision, its reason, and each check with
 *  its value, its limit and whether it passed. Measures the stage recorded beside its checks
 *  follow in a second table. */
export function Decision({
  title,
  record,
  kinds,
  signing = false,
}: {
  title: string;
  record: Record_ | null | undefined;
  kinds: Record<string, StatusKind>;
  /** Says whether the weights are signed, as the release decision does. */
  signing?: boolean;
}) {
  const notes: string[] = [];
  if (record?.reason) notes.push(record.reason);
  if (record?.finetune_base) notes.push(`The fine-tune starts from the ${record.finetune_base} weights.`);
  if (record && signing) notes.push(record.signed ? "The weights are signed." : "The weights are not signed.");
  const decision = record?.decision ?? "";
  const checks = record?.checks ?? [];
  const recorded = record?.recorded ?? [];
  const limited = new Set(checks.map((c) => c.check));
  return (
    <Section
      variant="card"
      collapsible={false}
      title={title}
      description={notes.length ? notes.join(" ") : undefined}
      beside={
        record ? (
          <Status kind={kinds[decision] ?? "pending"}>{decision}</Status>
        ) : (
          <span className="text-sm text-(--theme-muted-text-color)">not decided</span>
        )
      }
    >
      {checks.length > 0 && (
        <Table density="compact" flush caps={false} borderless panel={false}>
          <Table.Header>Check</Table.Header>
          <Table.Header className="text-right">Value</Table.Header>
          <Table.Header className="text-right">Limit</Table.Header>
          <Table.Header>Result</Table.Header>
          {checks.map((c, index) => (
            <tr key={`${c.check}/${index}`}>
              <Table.Item wrap>{c.check}</Table.Item>
              <Table.Item className="text-right tabular-nums">{short(c.value)}</Table.Item>
              <Table.Item className="text-right tabular-nums">{short(c.limit)}</Table.Item>
              <Table.Item>
                <Status kind={c.pass ? "done" : "failed"}>{c.pass ? "Pass" : "Fail"}</Status>
              </Table.Item>
            </tr>
          ))}
        </Table>
      )}
      {recorded.length > 0 && (
        <Table density="compact" flush caps={false} borderless panel={false} className={checks.length ? "mt-3" : undefined}>
          <Table.Header>Recorded with the decision</Table.Header>
          <Table.Header className="text-right">Net cases</Table.Header>
          <Table.Header>By category</Table.Header>
          {recorded.map((r) => (
            <tr key={r.measure}>
              <Table.Item wrap>{r.measure + (limited.has(r.measure) ? "" : " (no gate limit)")}</Table.Item>
              <Table.Item className="text-right tabular-nums">
                {r.value ?? ""}
                {r.cases != null ? ` of ${r.cases}` : ""}
              </Table.Item>
              <Table.Item wrap>
                {Object.entries(r.by_category ?? {})
                  .map(([category, lost]) => `${category} ${lost}`)
                  .join(", ")}
              </Table.Item>
            </tr>
          ))}
        </Table>
      )}
    </Section>
  );
}
