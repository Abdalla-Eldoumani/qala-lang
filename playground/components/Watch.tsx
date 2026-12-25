"use client";

import { useEffect, useMemo, useRef } from "react";
import { chunksOf } from "@/lib/disassembly";
import type { Qala } from "@/lib/use-qala";
import styles from "./Watch.module.css";

// The bytecode with the machine running through it: what it's about to do, the values
// on its stack, and the names it can see.
export function Watch({ qala }: { qala: Qala }) {
  const { compiled, watched, playing, step, play, startOver } = qala;
  const chunks = useMemo(() => (compiled?.disassembly ? chunksOf(compiled.disassembly) : []), [compiled]);
  const state = watched?.state;
  const over = watched !== null && watched.status !== "ran";
  const listing = useRef<HTMLDivElement>(null);
  const now = useRef<HTMLTableRowElement>(null);

  // Keep the next instruction in sight without moving the page.
  useEffect(() => {
    const [box, row] = [listing.current, now.current];
    if (!box || !row) return;
    const top = row.offsetTop - box.clientHeight / 2;
    if (row.offsetTop < box.scrollTop + 40 || row.offsetTop > box.scrollTop + box.clientHeight - 60) box.scrollTop = top;
  }, [state]);

  return (
    <section className={styles.watch} aria-labelledby="watch">
      <div className={styles.head}>
        <h2 id="watch">Watch it run</h2>
        <p>The compiler turns the program into small instructions, and a machine in this page runs them on a stack.</p>
      </div>
      {chunks.length === 0 ? (
        <p>There’s nothing to watch until the program compiles.</p>
      ) : (
        <>
          <div className={styles.controls}>
            <button type="button" className="button" onClick={() => step()} disabled={playing || over}>{watched ? "Next instruction" : "Start"}</button>
            <button type="button" className="button" onClick={() => step(true)} disabled={playing || over || !watched}>Next line</button>
            <button type="button" className="button" onClick={() => play(!playing)} disabled={over}>{playing ? "Pause" : "Play"}</button>
            <button type="button" className="button" onClick={startOver} disabled={!watched}>Start over</button>
            <p role="status">{over && (watched.status === "halted" ? "It finished." : watched.error?.message)}</p>
          </div>
          <div className={styles.machine}>
            <div className={styles.listing} ref={listing} tabIndex={0} role="region" aria-label="Bytecode">
              {chunks.map((chunk) => (
                <table key={chunk.id}>
                  <caption>{chunk.name}</caption>
                  <tbody>
                    {chunk.rows.map((row) => {
                      const next = !over && state?.chunk_index === chunk.id && state.ip === row.offset;
                      return (
                        <tr key={row.offset} ref={next ? now : undefined} data-now={next || undefined}>
                          <td>{row.offset}</td>
                          <td>{row.op}</td>
                          <td>{row.operand}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              ))}
            </div>
            <div>
              <h3>On the stack</h3>
              {state && state.stack.length > 0 ? (
                <ol className={styles.stack}>{[...state.stack].reverse().map((v, i) => <li key={state.stack.length - i}>{v.rendered} <small>{v.type_name}</small></li>)}</ol>
              ) : (
                <p className={styles.none}>{state ? "Nothing right now." : "Press Start."}</p>
              )}
            </div>
            <div>
              <h3>Names it can see</h3>
              {state && state.variables.length > 0 ? (
                <dl className={styles.names}>{state.variables.map((v) => <div key={v.name}><dt>{v.name}</dt><dd>{v.value.rendered}</dd></div>)}</dl>
              ) : (
                <p className={styles.none}>{state ? "None yet." : ""}</p>
              )}
              <h3>Printed so far</h3>
              {state && state.console.length > 0 ? <pre>{state.console.join("")}</pre> : <p className={styles.none}>{state ? "Nothing yet." : ""}</p>}
            </div>
          </div>
        </>
      )}
    </section>
  );
}
