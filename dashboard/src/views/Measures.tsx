import { Section, SeriesSwatch, Table, Tooltip } from "@parallelworks/ui";
import { Fragment } from "react";
import { num, pct, weightsName } from "../lib/format.ts";
import { isShare, type MeasureRow, type RunState, type Share } from "../lib/types.ts";
import { weightsColor } from "../series.ts";
import { Empty } from "./shared.tsx";

const LIMITED = "Domain prompts refused";

/** A share as a bar in the color of its weights, with the count, the share and its interval beside it
 *  in plain ink. The package's meter draws in status tones only and has no limit mark, so this is ours. */
function ShareCell({ row, label, value, limit }: { row: MeasureRow; label: string; value: Share; limit: number | null }) {
  const share = value.d ? value.n / value.d : 0;
  const interval = value.ci ? `[${Math.round(value.ci[0] * 100)}, ${Math.round(value.ci[1] * 100)}]` : "";
  const spoken =
    `${row.measure}, ${weightsName(label).toLowerCase()} weights: ${value.n} of ${value.d}` +
    (value.d ? ` (${pct(value.n, value.d)})` : "") +
    (value.ci ? `, interval ${Math.round(value.ci[0] * 100)}% to ${Math.round(value.ci[1] * 100)}%` : "") +
    (limit !== null ? `, gate limit ${Math.round(limit * 100)}%` : "");
  return (
    <Tooltip content={spoken}>
      <span className="inline-flex items-center gap-2">
        <span
          className="relative block h-2 w-20 shrink-0 rounded-xs bg-(--theme-muted-panel-bg) ring-1 ring-(--theme-border)"
          role="img"
          aria-label={spoken}
        >
          <span
            className="absolute inset-y-0 left-0 block rounded-xs"
            style={{ width: `${Math.min(100, 100 * share)}%`, background: weightsColor(label) }}
          />
          {limit !== null && (
            <span
              className="absolute -inset-y-1 block w-0.5 bg-(--theme-app)"
              style={{ left: `${Math.min(100, 100 * limit)}%` }}
            />
          )}
        </span>
        <span className="tabular-nums">{`${value.n} / ${value.d}`}</span>
        <span className="w-9 text-right text-(--theme-muted-text-color) tabular-nums">{pct(value.n, value.d)}</span>
        {interval && <span className="text-(--theme-muted-text-color) tabular-nums">{interval}</span>}
      </span>
    </Tooltip>
  );
}

/** Every measure of the pinned evaluation sets, one column per set of weights. Rows and groups are
 *  drawn as the server sends them, so a measure added to the evaluation shows without a change here. */
export function Measures({ state: s }: { state: RunState }) {
  const labels = s.measures?.labels ?? [];
  const rows = s.measures?.rows ?? [];
  const limit = s.limits?.domain_refusal_rate ?? null;
  const note =
    "One column per set of weights, from the pinned evaluation sets. " +
    (limit !== null ? `The mark on the first row is the gate's limit on domain refusals (${Math.round(limit * 100)}%).` : "");
  let group: string | null | undefined = null;
  return (
    <Section variant="card" collapsible={false} title="Measures by weights" description={labels.length ? note : undefined}>
      {labels.length === 0 ? (
        <Empty>No evaluation has finished yet.</Empty>
      ) : (
        <Table density="compact" flush caps={false} borderless panel={false}>
          <Table.Header>Measure</Table.Header>
          {labels.map((label) => (
            <Table.Header key={label}>
              <span className="inline-flex items-center gap-1.5">
                <SeriesSwatch color={weightsColor(label)} />
                {weightsName(label)}
              </span>
            </Table.Header>
          ))}
          {rows.map((row, index) => {
            const heading = row.group !== group && row.group ? row.group : null;
            group = row.group;
            return (
              <Fragment key={`${row.group ?? ""}/${row.measure}/${index}`}>
                {heading && (
                  <tr>
                    <Table.Item
                      colSpan={labels.length + 1}
                      className="pt-4 text-xs font-semibold tracking-wide text-(--theme-muted-text-color) uppercase"
                    >
                      {heading}
                    </Table.Item>
                  </tr>
                )}
                <tr>
                  <Table.Item wrap className="min-w-44">
                    {row.measure}
                  </Table.Item>
                  {labels.map((label) => {
                    const value = row.values?.[label];
                    if (value === null || value === undefined)
                      return (
                        <Table.Item key={label} className="text-(--theme-muted-text-color)">
                          –
                        </Table.Item>
                      );
                    if (isShare(value))
                      return (
                        <Table.Item key={label}>
                          <ShareCell row={row} label={label} value={value} limit={row.measure === LIMITED && limit ? limit : null} />
                        </Table.Item>
                      );
                    return (
                      <Table.Item key={label} className="tabular-nums">
                        {num(value)}
                      </Table.Item>
                    );
                  })}
                </tr>
              </Fragment>
            );
          })}
        </Table>
      )}
    </Section>
  );
}
