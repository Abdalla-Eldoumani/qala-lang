"use client";

import { useEffect, useState } from "react";
import { EXAMPLES, OPENING } from "@/lib/examples";
import { useQala } from "@/lib/use-qala";
import { Arm64 } from "./Arm64";
import { Output } from "./Output";
import { Sheet } from "./Sheet";
import { Watch } from "./Watch";
import styles from "./Playground.module.css";

const NONE: never[] = [];

export function Playground({ opening }: { opening: string }) {
  const qala = useQala(opening);
  const { status, source, compiled, functions, arm64, ran, watched, edit, run, stop } = qala;
  const [example, setExample] = useState<string>("");
  const shown = example !== "" ? example : source === opening ? OPENING.file : "";

  const start = () => {
    void run();
    document.getElementById("output")?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Enter" || !(e.ctrlKey || e.metaKey)) return;
      e.preventDefault();
      start();
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  });

  const open = async (file: string) => {
    const response = await fetch(`/examples/${file}.qala`);
    if (!response.ok) return;
    edit((await response.text()).trimEnd());
    setExample(file);
  };

  return (
    <main className={styles.page}>
      <div className={styles.bar}>
        <label>
          Program{" "}
          <select value={shown} onChange={(e) => void open(e.target.value)} disabled={status !== "ready"}>
            {shown === "" && <option value="">Yours</option>}
            {EXAMPLES.map((e) => <option key={e.file} value={e.file}>{e.name}</option>)}
          </select>
        </label>
        {ran?.still === "running" ? (
          <button type="button" className="button button-main" onClick={stop}>Stop</button>
        ) : (
          <button type="button" className="button button-main" onClick={start} disabled={status !== "ready"}>Run</button>
        )}
        {source === opening && compiled && !compiled.ok && <p>Try deleting line 6.</p>}
        {status === "loading" && <p role="status">Loading the compiler</p>}
        {status === "broken" && <p role="alert">This browser couldn’t load the compiler. A newer one, or a reload, usually does it.</p>}
      </div>
      <Sheet
        source={source}
        onChange={(text) => { setExample(""); edit(text); }}
        functions={functions.list}
        old={functions.old}
        diagnostics={compiled?.diagnostics ?? NONE}
        current={watched?.status === "ran" ? watched.state.current_line : 0}
      />
      {status === "ready" && (
        <>
          <Output qala={qala} />
          <Watch qala={qala} />
          {arm64 && compiled?.ok && <Arm64 result={arm64} />}
        </>
      )}
    </main>
  );
}
