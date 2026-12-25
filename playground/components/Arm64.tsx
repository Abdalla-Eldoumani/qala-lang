"use client";

import { useState } from "react";
import type { Arm64Result } from "@/lib/types";
import styles from "./Arm64.module.css";

export function Arm64({ result }: { result: Arm64Result }) {
  const [copied, setCopied] = useState(false);
  const { assembly, diagnostics } = result;
  const reason = diagnostics.find((d) => d.severity === 1);
  return (
    <section className={styles.arm} aria-labelledby="arm64">
      <h2 id="arm64">The same program in ARM64</h2>
      {assembly ? (
        <>
          <p>
            Qala writes this itself. To step through it, copy it into the{" "}
            <a href="https://aarch64-playground.com">AArch64 Playground</a>.
          </p>
          <button
            type="button"
            className="button"
            onClick={() => navigator.clipboard.writeText(assembly).then(() => setCopied(true), () => setCopied(false))}
          >
            {copied ? "Copied" : "Copy it"}
          </button>
          <pre tabIndex={0} aria-label="ARM64 assembly">{assembly}</pre>
        </>
      ) : (
        <p>
          The ARM64 side only takes integers, bools, functions, loops and printing so far, so it can’t do this one.
          {reason && <> Line {reason.line}: {reason.message}.</>}
        </p>
      )}
    </section>
  );
}
