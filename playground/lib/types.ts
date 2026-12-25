// What the compiler hands back. The names match the Rust structs in
// crates/qala-compiler/src/wasm.rs. A Rust None arrives as a missing key, so test
// these with `=== undefined`.

export interface Diagnostic {
  line: number;
  column: number;
  end_line: number;
  end_column: number;
  severity: number; // 0 is a warning, 1 an error
  message: string;
  category?: string;
  notes: string[];
  hint?: string;
  // The whole message the way the terminal prints it.
  rendered: string;
}

export type Effect = "io" | "alloc" | "panic";

// One call on the way from a function down to where the effect comes from.
export interface CallStep {
  fn: string;
  line: number;
  col: number;
  len: number;
  calls: string;
}

export interface FunctionReport {
  name: string; // "Order.save" for a method
  line: number;
  col: number;
  endLine: number;
  // What it says after `is`, or null when it says nothing.
  says: ("pure" | Effect)[] | null;
  does: ("pure" | Effect)[];
  ok: boolean;
  // One for each effect, and the shortest way down to it.
  why: { effect: Effect; path: CallStep[] }[];
}

export interface CompileResult {
  ok: boolean;
  disassembly?: string;
  diagnostics: Diagnostic[];
  rendered: string;
}

export interface Arm64Result {
  ok: boolean;
  assembly?: string;
  diagnostics: Diagnostic[];
  rendered: string;
}

export interface StateValue {
  rendered: string;
  type_name: string;
}

export interface NamedValue {
  name: string;
  value: StateValue;
}

export interface VmState {
  chunk_index: number;
  ip: number;
  current_line: number; // 0 when there is none
  stack: StateValue[]; // bottom first
  variables: NamedValue[];
  console: string[];
  leak_log: string[];
}

export interface StepResult {
  status: "ran" | "halted" | "error";
  state: VmState;
  error?: Diagnostic;
}

export interface ReplResult {
  ok: boolean;
  value?: StateValue;
  console: string[];
  error?: Diagnostic;
}
