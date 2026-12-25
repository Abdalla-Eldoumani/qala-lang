import type { CallStep, Effect, FunctionReport } from "./types";

// The note beside each function: what it said, and what the compiler found.

const SAYS = {
  pure: "I’m pure",
  io: "I do I/O",
  alloc: "I allocate",
  panic: "I can panic",
} as const;

const DOES: Record<Effect, string> = {
  io: "does I/O",
  alloc: "allocates",
  panic: "can panic",
};

export function said(fn: FunctionReport): string | null {
  if (fn.says === null || fn.says.length === 0) return null;
  const [first, ...rest] = fn.says.map((s) => SAYS[s]);
  return `${[first, ...rest].join(" and ")}.`;
}

type Words = (string | { name: string })[];

export interface Finding {
  // Set when the function said something that isn't so.
  denial?: string;
  // A string is words, an object is a name from the program.
  words: Words;
  // The way down to the effect, when it takes more than one call to see it.
  path?: CallStep[];
}

export function finding(fn: FunctionReport): Finding {
  const lead = fn.why[0];
  const quiet = fn.says === null || fn.says.length === 0;
  if (!lead) {
    if (quiet) return { words: ["It’s pure anyway."] };
    return { words: [fn.says!.includes("pure") ? "True." : "It doesn’t, but it’s allowed to say so."] };
  }
  const { path, effect } = lead;
  const far = path.length > 1 ? path : undefined;
  if (!fn.ok) {
    const denial = fn.says?.includes("pure") ? "It isn’t." : `It also ${DOES[effect]}.`;
    return { denial, path, words: ["It", ...calls(path)] };
  }
  if (!quiet) return { words: ["True."], path: far };
  return { words: ["It calls ", { name: path[0].calls }, ` on line ${path[0].line}, so it ${DOES[effect]}${far ? " too" : ""}.`], path: far };
}

// "calls tax on line 11, tax calls note, and note calls println."
function calls(path: CallStep[]): Words {
  return path.flatMap((step, i): Words => {
    const last = i === path.length - 1;
    if (i === 0) return [" calls ", { name: step.calls }, ` on line ${step.line}${last ? "." : ""}`];
    return [last ? ", and " : ", ", { name: step.fn }, " calls ", { name: step.calls }, last ? "." : ""];
  });
}
