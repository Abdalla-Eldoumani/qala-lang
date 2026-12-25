import type { Arm64Result, CompileResult, FunctionReport, ReplResult, StepResult, VmState } from "./types";

export interface QalaSession {
  compile(source: string): CompileResult;
  // Empty when the program doesn't parse, or a type in it is wrong.
  effects(source: string): FunctionReport[];
  compileArm64(source: string): Arm64Result;
  runFor(steps: number): StepResult;
  getState(): VmState;
  // One line at the prompt. It knows the functions of `program`, or of the one before it
  // when that's null.
  ask(line: string, program: string | null): ReplResult;
  free(): void;
}

// Loads the compiler and starts one session. It throws only when the browser can't
// load it at all. A program with mistakes in it comes back as data.
export async function loadQala(): Promise<QalaSession> {
  const { default: init, Qala } = await import("./wasm/qala_compiler.js");
  await init({ module_or_path: new URL("./wasm/qala_compiler_bg.wasm", import.meta.url) });
  const qala = new Qala();
  let prompt = new Qala();
  let knows = "";
  const accepted: string[] = [];
  return {
    compile: (source) => qala.compile(source),
    effects: (source) => qala.effects(source),
    compileArm64: (source) => qala.compile_arm64(source),
    runFor: (steps) => qala.run_for(steps),
    getState: () => qala.get_state(),
    ask: (line, program) => {
      if (program !== null && program !== knows) {
        prompt.free();
        prompt = new Qala();
        knows = program;
        for (const earlier of [program, ...accepted]) prompt.repl_eval(earlier);
      }
      const result: ReplResult = prompt.repl_eval(line);
      if (result.ok) accepted.push(line);
      return result;
    },
    free: () => {
      qala.free();
      prompt.free();
    },
  };
}
