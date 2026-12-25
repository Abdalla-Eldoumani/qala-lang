"use client";

import { useLayoutEffect, useMemo, useRef, useState } from "react";
import type { Diagnostic, FunctionReport } from "@/lib/types";
import { finding, said } from "@/lib/notes";
import { Editor, type Mark } from "./Editor";
import styles from "./Sheet.module.css";

interface Props {
  source: string;
  onChange: (source: string) => void;
  functions: readonly FunctionReport[];
  // True while the program doesn't parse and the notes are the last good ones.
  old: boolean;
  diagnostics: readonly Diagnostic[];
  current: number;
}

const ROW = 30;

// The program, a note beside every function, and a thread from the place that does the
// I/O up to the function that said it wouldn't.
export function Sheet({ source, onChange, functions, old, diagnostics, current }: Props) {
  const [picked, setPicked] = useState<string | null>(null);
  const followed = old ? undefined : functions.find((f) => f.name === picked && f.why.length > 0) ?? functions.find((f) => !f.ok && f.why.length > 0);
  const path = followed?.why[0].path;
  const lines = useMemo(() => source.split("\n"), [source]);

  const marks = useMemo(() => {
    const list: Mark[] = [];
    const text = (line: number) => lines[line - 1] ?? "";
    if (path) {
      for (const step of path) {
        const called = /^[^\s(]+/.exec(text(step.line).slice(step.col - 1, step.col - 1 + step.len));
        list.push({ line: step.line, col: step.col, len: called?.[0].length ?? step.len, className: "code-thread" });
        const fn = functions.find((f) => f.name === step.fn);
        const at = fn ? text(fn.line).indexOf(fn.name, fn.col) : -1;
        if (fn && at >= 0) list.push({ line: fn.line, col: at + 1, len: fn.name.length, className: "code-thread" });
      }
    }
    for (const fn of old ? [] : functions) {
      const claim = fn.ok ? null : /\bis\s+[a-z]+(\s*,\s*[a-z]+)*/.exec(text(fn.line));
      if (claim) list.push({ line: fn.line, col: claim.index + 1, len: claim[0].length, className: "code-lie" });
    }
    // An effect error is already told by the thread, so only the others get a squiggle.
    if (!path) {
      for (const d of diagnostics) {
        const end = d.end_line === d.line ? d.end_column : (lines[d.line - 1]?.length ?? 0) + 1;
        list.push({ line: d.line, col: d.column, len: Math.max(end - d.column, 1), className: d.severity === 1 ? "code-wrong" : "code-warning" });
      }
    }
    return list;
  }, [path, functions, old, diagnostics, lines]);

  // From the source of the effect back up, through each function on the way.
  const knots = path ? [...path].reverse().flatMap((step) => [step.line, functions.find((f) => f.name === step.fn)?.line ?? step.line]) : [];

  return (
    <div className={styles.sheet} style={{ "--lines": lines.length } as React.CSSProperties}>
      <div className={styles.code}>
        <Editor value={source} onChange={onChange} marks={marks} current={current} />
        {knots.length > 0 && <Thread key={knots.join()} knots={knots} lines={lines.length} />}
      </div>
      <Notes functions={functions} old={old} followed={followed?.name} onFollow={setPicked} />
    </div>
  );
}

function Thread({ knots, lines }: { knots: number[]; lines: number }) {
  const y = (line: number) => (line - 0.5) * ROW;
  const x = 40;
  let d = `M${x} ${y(knots[0])}`;
  for (let i = 1; i < knots.length; i++) {
    const [a, b] = [y(knots[i - 1]), y(knots[i])];
    const out = a === b ? 0 : Math.min(16 + Math.abs(b - a) * 0.13, 52);
    d += `C${x - out} ${a} ${x - out} ${b} ${x} ${b}`;
  }
  return (
    <svg className={styles.thread} viewBox={`0 0 ${x + 6} ${lines * ROW}`} preserveAspectRatio="none" aria-hidden="true">
      <path d={d} pathLength={1} />
      {knots.map((line, i) => <circle key={i} cx={x} cy={y(line)} r={3.5} />)}
    </svg>
  );
}

function Notes({ functions, old, followed, onFollow }: { functions: readonly FunctionReport[]; old: boolean; followed: string | undefined; onFollow: (name: string) => void }) {
  const list = useRef<HTMLOListElement>(null);

  // Each note starts level with its function, or under the note before it.
  useLayoutEffect(() => {
    const settle = () => {
      const items = [...list.current!.children] as HTMLElement[];
      const row = parseFloat(getComputedStyle(list.current!).getPropertyValue("--row"));
      const beside = getComputedStyle(list.current!).position === "relative";
      let below = 0;
      items.forEach((item, i) => {
        const top = Math.max((functions[i].line - 1) * row, below);
        item.style.top = beside ? `${top}px` : "";
        below = top + item.offsetHeight + 14;
      });
      list.current!.style.minHeight = beside ? `${below}px` : "";
    };
    settle();
    const watch = new ResizeObserver(settle);
    watch.observe(list.current!);
    document.fonts.ready.then(settle);
    return () => watch.disconnect();
  }, [functions]);

  return (
    <ol className={styles.notes} ref={list} data-old={old || undefined} aria-label="What each function says, and what it does">
      {functions.map((fn) => {
        const speech = said(fn);
        const { denial, words, path } = finding(fn);
        return (
          <li key={`${fn.name} ${fn.line}`}>
            <p className={styles.said}>
              <code>{fn.name}</code>
              {speech ? <> says <q>{speech}</q></> : " says nothing."}
            </p>
            <p>
              {denial && <strong>{denial} </strong>}
              {words.map((w, i) => (typeof w === "string" ? <span key={i}>{w}</span> : <code key={i}>{w.name}</code>))}
              {path && !old && followed !== fn.name && (
                <button type="button" onClick={() => onFollow(fn.name)}>
                  Show me
                </button>
              )}
            </p>
          </li>
        );
      })}
    </ol>
  );
}
