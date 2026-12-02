import { useCallback, useEffect, useState } from "react";
import type { RunList, RunState } from "./lib/types.ts";

/** A file the server answers beside the page, whatever path prefix the page is served under. */
function beside(file: string): string {
  const here = location.pathname.replace(/[^/]*\.[^/]*$/, "");
  return (here.endsWith("/") ? here : here + "/") + file;
}

export interface Polled {
  state: RunState | null;
  /** False while the last request failed; the last state stays on the page. */
  answering: boolean;
  /** When the state on the page was read. */
  read: Date | null;
}

/** Reads the state of one run every 5 seconds during a run and every 15 seconds otherwise. With no
 *  run named, the server answers with the run it shows first, so the page follows that choice. */
export function useRunState(run: string | null): Polled {
  const [polled, setPolled] = useState<Polled>({ state: null, answering: true, read: null });
  useEffect(() => {
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let wait = 5000;
    const url = beside("state.json") + (run ? `?run=${encodeURIComponent(run)}` : "");
    // Another run's state does not stay on the page under this run's name.
    setPolled((last) => (run && last.state && last.state.id !== run ? { state: null, answering: true, read: null } : last));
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
  }, [run]);
  return polled;
}

/** Reads the list of runs every 15 seconds. The last list stays while a request fails. */
export function useRuns(): RunList | null {
  const [list, setList] = useState<RunList | null>(null);
  useEffect(() => {
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const url = beside("runs.json");
    async function poll() {
      try {
        const response = await fetch(url, { cache: "no-store" });
        if (!response.ok) throw new Error(String(response.status));
        const read = (await response.json()) as RunList;
        if (!stopped) setList(read);
      } catch {
        // The header already says when the dashboard is not answering.
      }
      if (!stopped) timer = setTimeout(poll, 15000);
    }
    void poll();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, []);
  return list;
}

/** The run the page's address names in its `run` query, and a way to name another. The address
 *  changes in place, so a copied link opens the same run. */
export function useChosenRun(): [string | null, (run: string) => void] {
  const [chosen, setChosen] = useState<string | null>(() => new URLSearchParams(location.search).get("run"));
  const choose = useCallback((run: string) => {
    const address = new URL(location.href);
    address.searchParams.set("run", run);
    history.replaceState(null, "", address);
    setChosen(run);
  }, []);
  return [chosen, choose];
}
