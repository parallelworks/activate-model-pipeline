import { Section } from "@parallelworks/ui";
import { useLayoutEffect, useRef } from "react";
import { Empty } from "./shared.tsx";

/** The last lines of the run's log. It stays at its end as lines arrive, unless it was scrolled up. */
export function RunLog({ lines }: { lines: string[] }) {
  const ref = useRef<HTMLPreElement | null>(null);
  const atEnd = useRef(true);
  const text = lines.join("\n");
  useLayoutEffect(() => {
    const el = ref.current;
    if (el && atEnd.current) el.scrollTop = el.scrollHeight;
  }, [text]);
  return (
    <Section variant="card" collapsible={false} title="Run log" description="Last lines.">
      {lines.length === 0 ? (
        <Empty>No run log yet.</Empty>
      ) : (
        <pre
          ref={ref}
          tabIndex={0}
          aria-label="Run log, last lines"
          onScroll={(event) => {
            const el = event.currentTarget;
            atEnd.current = el.scrollHeight - el.scrollTop - el.clientHeight < 8;
          }}
          className="m-0 max-h-72 overflow-auto rounded-md bg-(--theme-muted-panel-bg) p-3 font-mono text-xs leading-5 whitespace-pre-wrap break-words text-(--theme-app)"
        >
          {text}
        </pre>
      )}
    </Section>
  );
}
