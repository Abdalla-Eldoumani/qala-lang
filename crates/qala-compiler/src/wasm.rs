//! what the playground calls. a [`Qala`] is one browser tab's session, and every
//! method gives back plain data.
//!
//! nothing here throws. a program that doesn't compile, one that goes wrong
//! while it runs and a `run` before any `compile` are all answers with an error
//! in them. each method has a twin ending in `_core` that returns Rust data, so
//! the tests don't need a browser.

use crate::chunk::Program;
use crate::diagnostics::{Diagnostic, MonacoDiagnostic};
use crate::errors::QalaError;
use crate::lexer::Lexer;
use crate::parser::Parser;
use crate::span::{LineIndex, Span};
use crate::typechecker::{self, QalaWarning};
use crate::typed_ast::TypedAst;
use crate::vm::{StateValue, StepOutcome, Vm, VmState};
use crate::{arm64, codegen, effects};
use wasm_bindgen::prelude::*;

#[derive(Debug, Clone, serde::Serialize)]
pub struct CompileResult {
    /// a program with warnings is still ok.
    pub ok: bool,
    /// the bytecode as a listing.
    pub disassembly: Option<String>,
    /// the errors, or the warnings when there are no errors.
    pub diagnostics: Vec<MonacoDiagnostic>,
    /// the same diagnostics as the text the command line prints.
    pub rendered: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Arm64Result {
    pub ok: bool,
    pub assembly: Option<String>,
    pub diagnostics: Vec<MonacoDiagnostic>,
    /// the same diagnostics as the text the command line prints.
    pub rendered: String,
}

/// one function of the program: what it says it does and what it does.
#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FnEffects {
    /// `total`, or `Point.show` for a method.
    pub name: String,
    /// where its `fn` starts, and the line of its closing brace.
    pub line: u32,
    pub col: u32,
    pub end_line: u32,
    /// the words after `is`, or nothing when there is no `is`.
    pub says: Option<Vec<&'static str>>,
    pub does: Vec<&'static str>,
    /// whether what it says covers what it does.
    pub ok: bool,
    /// for every effect in `does`, the shortest way down to the cause.
    pub why: Vec<Why>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Why {
    pub effect: &'static str,
    pub path: Vec<Step>,
}

/// one call on the way to an effect: `function` calls `calls`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Step {
    #[serde(rename = "fn")]
    pub function: String,
    pub line: u32,
    pub col: u32,
    /// how much of the line the call takes up.
    pub len: u32,
    pub calls: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct RunResult {
    pub ok: bool,
    /// everything as it was when the program stopped.
    pub state: VmState,
    pub error: Option<MonacoDiagnostic>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct StepResult {
    /// `ran` when there is more to do, `halted` at the end, or `error`.
    pub status: &'static str,
    pub state: VmState,
    pub error: Option<MonacoDiagnostic>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ReplResult {
    pub ok: bool,
    pub value: Option<StateValue>,
    /// what this line printed.
    pub console: Vec<String>,
    pub error: Option<MonacoDiagnostic>,
}

/// the state of a session that hasn't compiled anything.
fn empty_state() -> VmState {
    VmState {
        chunk_index: 0,
        ip: 0,
        current_line: 0,
        stack: Vec::new(),
        variables: Vec::new(),
        console: Vec::new(),
        leak_log: Vec::new(),
    }
}

fn nothing_compiled() -> MonacoDiagnostic {
    Diagnostic::from(QalaError::Runtime {
        span: Span::new(0, 0),
        message: "no program compiled, call compile() first".to_string(),
    })
    .to_monaco("")
}

/// diagnostics as data and as text.
fn shown(
    diagnostics: impl IntoIterator<Item = Diagnostic>,
    src: &str,
) -> (Vec<MonacoDiagnostic>, String) {
    let data: Vec<_> = diagnostics.into_iter().map(|d| d.to_monaco(src)).collect();
    let text: Vec<_> = data.iter().map(|d| d.rendered.as_str()).collect();
    let text = text.join("\n");
    (data, text)
}

fn check(src: &str) -> Result<(TypedAst, Vec<QalaWarning>), Vec<QalaError>> {
    let tokens = Lexer::tokenize(src).map_err(|e| vec![e])?;
    let ast = Parser::parse(&tokens).map_err(|e| vec![e])?;
    match typechecker::check_program(&ast, src) {
        (typed, errors, warnings) if errors.is_empty() => Ok((typed, warnings)),
        (_, errors, _) => Err(errors),
    }
}

fn compile(src: &str) -> Result<(Program, Vec<QalaWarning>), Vec<QalaError>> {
    let (typed, warnings) = check(src)?;
    let mut program = codegen::compile_program(&typed, src)?;
    program.optimize();
    Ok((program, warnings))
}

/// the results are numbers, strings and lists of them, so this can't fail. if it
/// ever did, `null` is still better than an exception.
fn to_js<T: serde::Serialize>(value: &T) -> JsValue {
    serde_wasm_bindgen::to_value(value).unwrap_or(JsValue::NULL)
}

#[wasm_bindgen]
pub struct Qala {
    /// the last program that compiled, and its text.
    program: Option<Program>,
    src: String,
    vm: Option<Vm>,
    repl: Vm,
}

impl Default for Qala {
    fn default() -> Self {
        Self::new()
    }
}

impl Qala {
    fn compile_core(&mut self, src: &str) -> CompileResult {
        let (program, warnings) = match compile(src) {
            Ok(compiled) => compiled,
            Err(errors) => {
                let (diagnostics, rendered) = shown(errors.into_iter().map(Diagnostic::from), src);
                return CompileResult {
                    ok: false,
                    disassembly: None,
                    diagnostics,
                    rendered,
                };
            }
        };
        let (diagnostics, rendered) = shown(warnings.iter().map(Diagnostic::from), src);
        let disassembly = program.disassemble();
        self.vm = Some(Vm::new(program.clone(), src.to_string()));
        self.program = Some(program);
        self.src = src.to_string();
        CompileResult {
            ok: true,
            disassembly: Some(disassembly),
            diagnostics,
            rendered,
        }
    }

    fn compile_arm64_core(&self, src: &str) -> Arm64Result {
        match check(src).and_then(|(typed, _)| arm64::compile_arm64(&typed)) {
            Ok(assembly) => Arm64Result {
                ok: true,
                assembly: Some(assembly),
                diagnostics: Vec::new(),
                rendered: String::new(),
            },
            Err(errors) => {
                let (diagnostics, rendered) = shown(errors.into_iter().map(Diagnostic::from), src);
                Arm64Result {
                    ok: false,
                    assembly: None,
                    diagnostics,
                    rendered,
                }
            }
        }
    }

    /// what every function says and does. an effect error doesn't stop this,
    /// since that is when it is most use. any other error does, and then the
    /// list is empty.
    fn effects_core(&self, src: &str) -> Vec<FnEffects> {
        let Ok(tokens) = Lexer::tokenize(src) else {
            return Vec::new();
        };
        let Ok(ast) = Parser::parse(&tokens) else {
            return Vec::new();
        };
        let checked = typechecker::check(&ast, src);
        if !checked.errors.iter().all(QalaError::is_about_effects) {
            return Vec::new();
        }
        let effects = &checked.effects;
        let lines = LineIndex::new(src);
        let at = |offset: usize| {
            let (line, col) = lines.location_utf16(src, offset);
            (line as u32, col as u32)
        };
        let step = |step: effects::Step| {
            let (line, col) = at(step.call.span.start as usize);
            let call = step.call.span.slice(src).lines().next().unwrap_or("");
            Step {
                function: step.body.key.to_string(),
                line,
                col,
                len: call.encode_utf16().count() as u32,
                calls: step.call.name.clone(),
            }
        };
        let why = |key: &effects::FnKey, effect: effects::EffectSet| Why {
            effect: effect.names()[0],
            path: effects.why(key, effect).into_iter().map(step).collect(),
        };
        let function = |body: &effects::Body| {
            let does = effects.does(&body.key);
            let (line, col) = at(body.span.start as usize);
            FnEffects {
                name: body.key.to_string(),
                line,
                col,
                end_line: at(body.span.end()).0,
                says: body.says.map(|says| says.names()),
                does: does.names(),
                ok: body.says.is_none_or(|says| does.is_subset_of(says)),
                why: does.each().map(|effect| why(&body.key, effect)).collect(),
            }
        };
        effects.bodies.iter().map(function).collect()
    }

    fn run_core(&mut self) -> RunResult {
        let Some(vm) = &mut self.vm else {
            return RunResult {
                ok: false,
                state: empty_state(),
                error: Some(nothing_compiled()),
            };
        };
        let result = vm.run();
        RunResult {
            ok: result.is_ok(),
            state: vm.get_state(),
            error: result
                .err()
                .map(|error| Diagnostic::from(error).to_monaco(&self.src)),
        }
    }

    /// run at most `steps` instructions.
    fn step_core(&mut self, steps: u32) -> StepResult {
        let Some(vm) = &mut self.vm else {
            return StepResult {
                status: "error",
                state: empty_state(),
                error: Some(nothing_compiled()),
            };
        };
        let mut result = Ok(StepOutcome::Ran);
        for _ in 0..steps {
            result = vm.step();
            if result != Ok(StepOutcome::Ran) {
                break;
            }
        }
        StepResult {
            status: match result {
                Ok(StepOutcome::Ran) => "ran",
                Ok(StepOutcome::Halted) => "halted",
                Err(_) => "error",
            },
            state: vm.get_state(),
            error: result
                .err()
                .map(|error| Diagnostic::from(error).to_monaco(&self.src)),
        }
    }

    fn disassemble_core(&self) -> String {
        match &self.program {
            Some(program) => program.disassemble(),
            None => "; no program compiled, call compile() first".to_string(),
        }
    }

    fn repl_eval_core(&mut self, line: &str) -> ReplResult {
        let result = self.repl.repl_eval(line);
        let console = self.repl.take_output();
        match result {
            Ok(value) => {
                let (rendered, type_name) = self.repl.render_value(value);
                ReplResult {
                    ok: true,
                    value: Some(StateValue {
                        rendered,
                        type_name,
                    }),
                    console,
                    error: None,
                }
            }
            // the place is one in the REPL's own program, with all the earlier
            // lines in it, so only the message is of use.
            Err(error) => ReplResult {
                ok: false,
                value: None,
                console,
                error: Some(Diagnostic::from(error).to_monaco("")),
            },
        }
    }
}

#[wasm_bindgen]
impl Qala {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Qala {
        Qala {
            program: None,
            src: String::new(),
            vm: None,
            repl: Vm::new_repl(),
        }
    }

    /// compile a program and get it ready to run. gives back a `CompileResult`.
    pub fn compile(&mut self, source: &str) -> JsValue {
        to_js(&self.compile_core(source))
    }

    /// the program as AArch64 assembly, in an `Arm64Result`.
    pub fn compile_arm64(&self, source: &str) -> JsValue {
        to_js(&self.compile_arm64_core(source))
    }

    /// what every function in the source says and does, as a `FnEffects[]`.
    /// unlike the other results this one uses `null`, for a function that says
    /// nothing.
    pub fn effects(&self, source: &str) -> JsValue {
        use serde::Serialize;
        let nulls = serde_wasm_bindgen::Serializer::new().serialize_missing_as_null(true);
        self.effects_core(source)
            .serialize(&nulls)
            .unwrap_or(JsValue::NULL)
    }

    /// run the compiled program to its end. gives back a `RunResult`.
    pub fn run(&mut self) -> JsValue {
        to_js(&self.run_core())
    }

    /// run one instruction. gives back a `StepResult`.
    pub fn step(&mut self) -> JsValue {
        to_js(&self.step_core(1))
    }

    /// run at most this many instructions, so that a page can stay awake during
    /// a long program and offer to stop it. gives back a `StepResult`.
    pub fn run_for(&mut self, steps: u32) -> JsValue {
        to_js(&self.step_core(steps))
    }

    /// where the program is, as a `VmState`.
    pub fn get_state(&self) -> JsValue {
        to_js(&self.vm.as_ref().map_or_else(empty_state, Vm::get_state))
    }

    /// the compiled program's bytecode as a listing.
    pub fn disassemble(&self) -> JsValue {
        to_js(&self.disassemble_core())
    }

    /// run one line in a session of its own, where the earlier lines still
    /// count. gives back a `ReplResult`.
    pub fn repl_eval(&mut self, source: &str) -> JsValue {
        to_js(&self.repl_eval_core(source))
    }

    /// forget everything.
    pub fn reset(&mut self) -> JsValue {
        *self = Qala::new();
        JsValue::NULL
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXAMPLE: &str = "fn note(message: str) {
    println(\"[note] {message}\")
}

fn tax(price: i64) -> i64 {
    note(\"\u{1f600} tax on {price}\")
    return price * 5 / 100
}

fn total(price: i64) -> i64 is pure {
    return price + tax(price)
}

fn main() is io {
    println(\"total: {total(200)}\")
}";

    /// `total does io: total 11:20+10 tax, tax 6:5+27 note, ...`
    fn described(functions: &[FnEffects]) -> Vec<String> {
        let mut out = Vec::new();
        for f in functions {
            let says = f.says.as_ref().map_or("-".to_string(), |s| s.join(","));
            let place = format!("{}:{}-{}", f.line, f.col, f.end_line);
            out.push(format!("{} {place} says {says} ok {}", f.name, f.ok));
            for why in &f.why {
                let step = |s: &Step| {
                    let (from, to) = (&s.function, &s.calls);
                    format!("{from} {}:{}+{} {to}", s.line, s.col, s.len)
                };
                let path: Vec<String> = why.path.iter().map(step).collect();
                out.push(format!("  {}: {}", why.effect, path.join(", ")));
            }
        }
        out
    }

    #[test]
    fn effects_come_with_the_way_down_to_their_cause() {
        // columns and lengths count the emoji as two, like a browser does.
        assert_eq!(
            described(&Qala::new().effects_core(EXAMPLE)),
            [
                "note 1:1-3 says - ok true",
                "  io: note 2:5+27 println",
                "tax 5:1-8 says - ok true",
                "  io: tax 6:5+25 note, note 2:5+27 println",
                "total 10:1-12 says pure ok false",
                "  io: total 11:20+10 tax, tax 6:5+25 note, note 2:5+27 println",
                "main 14:1-16 says io ok true",
                "  io: main 15:5+30 println",
            ]
        );
    }

    #[test]
    fn effects_are_there_unless_something_else_is_wrong() {
        let qala = Qala::new();
        assert!(!check(EXAMPLE).expect_err("an effect error").is_empty());
        assert!(qala.effects_core("fn main( {").is_empty());
        assert!(
            qala.effects_core("fn main() { let x: i64 = \"a\" }")
                .is_empty()
        );
    }

    #[test]
    fn a_failed_compile_has_its_errors_as_data_and_as_text() {
        let result = Qala::new().compile_core(EXAMPLE);
        assert!(!result.ok && result.disassembly.is_none());
        let [error] = result.diagnostics.as_slice() else {
            panic!("{:?}", result.diagnostics);
        };
        assert_eq!((error.line, error.column), (11, 20));
        assert_eq!((error.end_line, error.end_column), (11, 30));
        assert_eq!(
            error.message,
            "pure function `total` calls io function `tax`"
        );
        assert_eq!(
            error.notes[0],
            "it gets there through tax -> note -> println"
        );
        assert_eq!(result.rendered, error.rendered);
        assert!(
            result
                .rendered
                .starts_with(&format!("error: {}", error.message))
        );
    }

    #[test]
    fn a_program_compiles_and_runs() {
        let mut qala = Qala::new();
        let result = qala.compile_core("fn main() { let x = 1 println(\"hi\") }");
        assert!(result.ok);
        // `x` is never used, which is only a warning.
        assert_eq!(result.diagnostics[0].severity, 0);
        assert_eq!(result.disassembly, Some(qala.disassemble_core()));
        let run = qala.run_core();
        assert!(run.ok);
        assert_eq!(run.state.console, ["hi\n"]);
    }

    #[test]
    fn a_long_program_can_run_in_pieces() {
        let mut qala = Qala::new();
        qala.compile_core("fn main() { println(\"on\") while true { } }");
        let first = qala.step_core(1000);
        assert_eq!((first.status, first.state.console.len()), ("ran", 1));
        qala.compile_core("fn main() { println(\"{1 / len(\"\")}\") }");
        let failed = qala.step_core(1000);
        assert_eq!(failed.status, "error");
        assert_eq!(failed.error.expect("an error").message, "division by zero");
        qala.compile_core("fn main() { }");
        assert_eq!(qala.step_core(1000).status, "halted");
    }

    #[test]
    fn assembly_comes_with_its_errors_too() {
        let qala = Qala::new();
        let fine = qala.compile_arm64_core("fn main() { println(\"hi\") }");
        assert!(fine.ok && fine.assembly.is_some());
        let float = qala.compile_arm64_core("fn main() { let x = 1.5 }");
        assert!(!float.ok && float.assembly.is_none());
        assert!(float.rendered.contains("floats"));
    }

    #[test]
    fn nothing_has_been_compiled_at_first_or_after_a_reset() {
        let mut qala = Qala::new();
        qala.compile_core("fn main() { }");
        qala.reset();
        assert!(!qala.run_core().ok);
        assert_eq!(qala.step_core(1).status, "error");
        assert!(qala.disassemble_core().starts_with("; no program"));
    }

    #[test]
    fn the_repl_keeps_what_worked() {
        let mut qala = Qala::new();
        assert!(qala.repl_eval_core("let x = 5").ok);
        let failed = qala.repl_eval_core("y");
        assert_eq!(failed.error.expect("no y").message, "undefined name `y`");
        let printed = qala.repl_eval_core("println(\"{x}\")");
        assert_eq!(printed.console, ["5\n"]);
        let value = qala.repl_eval_core("x + 1").value.expect("a value");
        assert_eq!(
            (value.rendered, value.type_name),
            ("6".into(), "i64".into())
        );
    }
}
