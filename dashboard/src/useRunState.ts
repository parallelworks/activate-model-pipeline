import { useEffect, useState } from "react";
import type { RunState } from "./lib/types.ts";

/** state.json beside the page, whatever path prefix the page is served under. */
function stateUrl(): string {
  const here = location.pathname.replace(/[^/]*\.[^/]*$/, "");
  return (here.endsWith("/") ? here : here + "/") + "state.json";
}

export interface Polled {
  state: RunState | null;
  /** False while the last request failed; the last state stays on the page. */
  answering: boolean;
  /** When the state on the page was read. */
  read: Date | null;
}

/** Reads the run state every 5 seconds during a run and every 15 seconds otherwise. */
export function useRunState(): Polled {
  const [polled, setPolled] = useState<Polled>({ state: null, answering: true, read: null });
  useEffect(() => {
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let wait = 5000;
    const url = stateUrl();
    async function poll() {
      try {
        const response = await fetch(url, { cache: "no-store" });
        if (!response.ok) throw new Error(String(response.status));
        const state = (await response.json()) as RunState;
        if (stopped) return;
        wait = state.run?.state === "running" ? 5000 : 15000;
        setPolled({ state, answering: true, read: new Date() });
      } catch {
        if (stopped) return;
        setPolled((last) => ({ ...last, answering: false }));
      }
      timer = setTimeout(poll, wait);
    }
    void poll();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, []);
  return polled;
}
