"use client";

import { useState } from "react";
import type { Qala } from "@/lib/use-qala";
import styles from "./Output.module.css";

interface Asked {
  line: string;
  answer: string;
  wrong: boolean;
}

// The compiler puts a line from the prompt between braces, so the end of the line is a }.
const ended = (line: string, message: string) => (line.includes("}") ? message : message.replace("found `}`", "found the end of the line"));

export function Output({ qala }: { qala: Qala }) {
  const { compiled, ran } = qala;
  const [asked, setAsked] = useState<Asked[]>([]);
  const [line, setLine] = useState("");

  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    if (line.trim() === "") return;
    const result = qala.ask(line);
    if (!result) return;
    const answer = [...result.console, ...(result.value && result.value.rendered !== "()" ? [result.value.rendered] : []), ...(result.error ? [ended(line, result.error.message)] : [])];
    setAsked([...asked, { line, answer: answer.join("\n"), wrong: !result.ok }]);
    setLine("");
  };

  const printed = ran?.state.console.join("") ?? "";
  return (
    <section className={styles.output} aria-labelledby="output">
      <h2 id="output">Output</h2>
      <div className={styles.terminal}>
        <div role="status">
          {compiled && compiled.rendered !== "" && <pre tabIndex={0}>{compiled.rendered}</pre>}
          {compiled?.ok && ran === null && <p>It compiles. Press Run, or Ctrl and Enter.</p>}
          {ran && printed !== "" && <pre tabIndex={0}>{printed}</pre>}
          {ran?.status === "halted" && printed === "" && <p>It ran and printed nothing.</p>}
          {ran?.still === "stopped" && <p>You stopped it.</p>}
          {ran?.still === "printed too much" && <p>It had printed {ran.state.console.length.toLocaleString("en")} times and wasn’t done, so the page stopped it.</p>}
          {ran?.error && <pre tabIndex={0} className={styles.wrong}>{ran.error.rendered}</pre>}
          {ran?.state.leak_log.map((leak) => <pre key={leak} className={styles.wrong}>{leak}</pre>)}
        </div>
        {asked.map((a, i) => (
          <div key={i}>
            <p>qala&gt; {a.line}</p>
            {a.answer !== "" && <pre className={`${styles.answer} ${a.wrong ? styles.wrong : ""}`}>{a.answer}</pre>}
          </div>
        ))}
        <form onSubmit={submit}>
          <label htmlFor="ask">qala&gt;</label>
          <input id="ask" value={line} onChange={(e) => setLine(e.target.value)} placeholder="6 * 7" spellCheck={false} autoComplete="off" autoCapitalize="off" />
        </form>
      </div>
    </section>
  );
}
