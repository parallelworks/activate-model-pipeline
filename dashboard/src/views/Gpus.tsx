import { Meter, Section } from "@parallelworks/ui";
import type { Gpu } from "../lib/types.ts";
import { Empty } from "./shared.tsx";

/** Memory in use on each GPU of the host, and how busy it is. */
export function Gpus({ gpus }: { gpus: Gpu[] }) {
  return (
    <Section variant="card" collapsible={false} title="GPU memory">
      {gpus.length === 0 ? (
        <Empty>No GPU reported.</Empty>
      ) : (
        <div className="flex flex-col gap-4">
          {gpus.map((g) => {
            const amounts =
              `${(g.used_mb / 1024).toFixed(1)} of ${(g.total_mb / 1024).toFixed(1)} GB` +
              (g.utilization != null ? `, ${g.utilization}% busy` : "");
            return (
              <Meter
                key={g.index}
                label={`GPU ${g.index}: ${g.name}`}
                value={g.used_mb}
                max={g.total_mb || 1}
                tone="info"
                showValue="none"
                detail={amounts}
                getAriaValueText={() => amounts}
              />
            );
          })}
        </div>
      )}
    </Section>
  );
}
