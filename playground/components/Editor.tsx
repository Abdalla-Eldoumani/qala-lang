"use client";

import { useEffect, useRef } from "react";
import { defaultKeymap, history, historyKeymap } from "@codemirror/commands";
import { bracketMatching, indentOnInput, indentUnit } from "@codemirror/language";
import { EditorState, RangeSetBuilder, StateEffect, StateField } from "@codemirror/state";
import { Decoration, EditorView, keymap, lineNumbers, type DecorationSet } from "@codemirror/view";
import { qalaLanguage } from "@/lib/language";

export interface Mark {
  line: number; // 1-based, and so is col
  col: number;
  len: number;
  className: string;
}

interface Props {
  value: string;
  onChange: (value: string) => void;
  marks: readonly Mark[];
  // The line that is running, when the program is being watched.
  current: number;
}

const setMarks = StateEffect.define<{ marks: readonly Mark[]; current: number }>();

const drawn = StateField.define<DecorationSet>({
  create: () => Decoration.none,
  update(value, tr) {
    let next = value.map(tr.changes);
    for (const effect of tr.effects) {
      if (!effect.is(setMarks)) continue;
      const { doc } = tr.state;
      const build = new RangeSetBuilder<Decoration>();
      const { marks, current } = effect.value;
      if (current > 0 && current <= doc.lines) build.add(doc.line(current).from, doc.line(current).from, Decoration.line({ class: "code-now" }));
      for (const m of [...marks].sort((a, b) => a.line - b.line || a.col - b.col)) {
        if (m.line < 1 || m.line > doc.lines) continue;
        const line = doc.line(m.line);
        const from = Math.min(line.from + m.col - 1, line.to);
        const to = Math.min(from + m.len, line.to);
        if (to > from) build.add(from, to, Decoration.mark({ class: m.className }));
      }
      next = build.finish();
    }
    return next;
  },
  provide: (f) => EditorView.decorations.from(f),
});

export function Editor({ value, onChange, marks, current }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const view = useRef<EditorView | null>(null);
  const change = useRef(onChange);
  useEffect(() => {
    change.current = onChange;
  });

  useEffect(() => {
    const editor = new EditorView({
      parent: host.current!,
      state: EditorState.create({
        extensions: [
          lineNumbers(), history(), bracketMatching(), indentOnInput(), indentUnit.of("    "), qalaLanguage, drawn,
          keymap.of([...defaultKeymap, ...historyKeymap]),
          EditorView.contentAttributes.of({ "aria-label": "Qala program", tabindex: "0", autocapitalize: "off", autocorrect: "off", spellcheck: "false" }),
          EditorView.updateListener.of((u) => {
            if (u.docChanged && !u.transactions.some((t) => t.isUserEvent("load"))) change.current(u.state.doc.toString());
          }),
        ],
      }),
    });
    view.current = editor;
    return () => editor.destroy();
  }, []);

  useEffect(() => {
    const editor = view.current!;
    if (editor.state.doc.toString() === value) return;
    editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: value }, userEvent: "load" });
  }, [value]);

  useEffect(() => {
    view.current!.dispatch({ effects: setMarks.of({ marks, current }) });
  }, [marks, current, value]);

  return <div ref={host} />;
}
