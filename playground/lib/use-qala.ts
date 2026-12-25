"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { loadQala, type QalaSession } from "./compiler";
import type { Arm64Result, CompileResult, FunctionReport, ReplResult, StepResult } from "./types";

const SAVED = "qala.program";
const TICK = 260;
// A program that prints forever would fill the tab's memory.
const MOST_PRINTED = 5000;

export interface Run extends StepResult {
  // Set while it runs, and after somebody or the page has stopped it.
  still?: "running" | "stopped" | "printed too much";
}

function saved(): string | null {
  try {
    return localStorage.getItem(SAVED);
  } catch {
    return null;
  }
}

function save(source: string) {
  try {
    localStorage.setItem(SAVED, source);
  } catch {
    // Private windows can refuse. The program just isn't there next time.
  }
}

// One compiler session for the page. Every edit is checked right away, Run runs the
// whole program, and watching steps through a second copy of it.
export function useQala(opening: string) {
  const session = useRef<QalaSession | null>(null);
  // Each run has a number, and a slice of an old one stops when it sees a newer.
  const runs = useRef(0);
  const [status, setStatus] = useState<"loading" | "ready" | "broken">("loading");
  const [source, setSource] = useState(opening);
  const [compiled, setCompiled] = useState<CompileResult | null>(null);
  const [functions, setFunctions] = useState<{ list: FunctionReport[]; old: boolean }>({ list: [], old: false });
  const [arm64, setArm64] = useState<Arm64Result | null>(null);
  const [ran, setRan] = useState<Run | null>(null);
  const [watched, setWatched] = useState<StepResult | null>(null);
  const [playing, setPlaying] = useState(false);

  const check = useCallback((text: string) => {
    if (!session.current) return;
    runs.current++;
    const result = session.current.compile(text);
    const list = session.current.effects(text);
    setCompiled(result);
    // Half a line typed is no program, so the last notes stay until there is one again.
    setFunctions((last) => (list.length === 0 && !result.ok ? { ...last, old: true } : { list, old: false }));
    setArm64(session.current.compileArm64(text));
    setRan(null);
    setWatched(null);
    setPlaying(false);
  }, []);

  useEffect(() => {
    let gone = false;
    loadQala().then(
      (loaded) => {
        if (gone) return loaded.free();
        session.current = loaded;
        const text = saved() ?? opening;
        setStatus("ready");
        setSource(text);
        check(text);
      },
      () => !gone && setStatus("broken"),
    );
    return () => {
      gone = true;
    };
  }, [opening, check]);

  const edit = (text: string) => {
    setSource(text);
    save(text);
    check(text);
  };

  // Runs in slices of about 30 ms, so the page can draw and Stop can be pressed.
  const run = async () => {
    const s = session.current;
    if (!s || !s.compile(source).ok) return;
    const mine = ++runs.current;
    setPlaying(false);
    setWatched(null);
    for (let steps = 20_000; ; ) {
      const from = performance.now();
      const result = s.runFor(steps);
      const took = performance.now() - from;
      if (result.status !== "ran") return setRan(result);
      if (result.state.console.length > MOST_PRINTED) return setRan({ ...result, still: "printed too much" });
      setRan({ ...result, still: "running" });
      steps = Math.max(1000, Math.round((steps * 30) / Math.max(took, 1)));
      await new Promise((next) => setTimeout(next));
      if (runs.current !== mine) return;
    }
  };

  const stop = () => {
    runs.current++;
    setRan((r) => r && { ...r, still: "stopped" });
  };

  // Steps once, or on to the next line of the program.
  const step = useCallback((toLine = false) => {
    const s = session.current;
    if (!s) return;
    if (watched === null || watched.status !== "ran") {
      if (!s.compile(source).ok) return;
      runs.current++;
      setRan(null);
      setWatched({ status: "ran", state: s.getState() });
      return;
    }
    const from = `${watched.state.chunk_index} ${watched.state.current_line}`;
    let next = s.runFor(1);
    while (toLine && next.status === "ran" && `${next.state.chunk_index} ${next.state.current_line}` === from) next = s.runFor(1);
    setWatched(next);
    if (next.status !== "ran") setPlaying(false);
  }, [source, watched]);

  useEffect(() => {
    if (!playing) return;
    const timer = setTimeout(() => step(), TICK);
    return () => clearTimeout(timer);
  }, [playing, step]);

  return {
    status, source, compiled, functions, arm64, ran, watched, playing, edit, run, stop, step,
    play: setPlaying,
    startOver: () => {
      setWatched(null);
      setPlaying(false);
    },
    ask: (line: string): ReplResult | null => session.current?.ask(line, compiled?.ok ? source : null) ?? null,
  };
}

export type Qala = ReturnType<typeof useQala>;
