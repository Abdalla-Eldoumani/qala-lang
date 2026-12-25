//! `qala run`, `qala check` and `qala build`. what a program prints goes to
//! stdout, and everything about the program goes to stderr. the exit code is 1
//! when there was an error.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use qala_compiler::chunk::Program;
use qala_compiler::diagnostics::Diagnostic;
use qala_compiler::errors::QalaError;
use qala_compiler::lexer::Lexer;
use qala_compiler::parser::Parser;
use qala_compiler::typechecker::check_program;
use qala_compiler::typed_ast::TypedAst;
use qala_compiler::vm::{StepOutcome, Vm};
use qala_compiler::{arm64, codegen};

use crate::Target;

/// something went wrong and is already on stderr.
struct Failed;

struct Source {
    path: String,
    text: String,
}

impl Source {
    fn read(file: &Path) -> Result<Source, Failed> {
        let path = file.display().to_string();
        match std::fs::read_to_string(file) {
            Ok(text) => Ok(Source { path, text }),
            Err(e) => {
                eprintln!("error: cannot read '{path}': {e}");
                Err(Failed)
            }
        }
    }

    fn report(&self, diagnostics: impl IntoIterator<Item = Diagnostic>) {
        for diagnostic in diagnostics {
            let text = diagnostic.render(&self.path, &self.text);
            // `eprintln!` would panic when nobody reads the rest, like `| head`.
            let _ = writeln!(std::io::stderr(), "{text}");
        }
    }

    fn fail(&self, errors: Vec<QalaError>) -> Failed {
        self.report(errors.into_iter().map(Diagnostic::from));
        Failed
    }

    fn check(&self) -> Result<TypedAst, Failed> {
        let tokens = Lexer::tokenize(&self.text).map_err(|e| self.fail(vec![e]))?;
        let ast = Parser::parse(&tokens).map_err(|e| self.fail(vec![e]))?;
        let (typed, errors, warnings) = check_program(&ast, &self.text);
        let result = match errors.is_empty() {
            true => Ok(typed),
            false => Err(self.fail(errors)),
        };
        self.report(warnings.iter().map(Diagnostic::from));
        result
    }

    fn compile(&self) -> Result<Program, Failed> {
        let typed = self.check()?;
        let program = codegen::compile_program(&typed, &self.text);
        let mut program = program.map_err(|errors| self.fail(errors))?;
        program.optimize();
        Ok(program)
    }
}

fn exit_code(result: Result<(), Failed>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(Failed) => ExitCode::from(1),
    }
}

/// what `open` does in a program that runs here.
pub fn open_file(path: &str) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}

pub fn run(file: &Path) -> ExitCode {
    exit_code(run_file(file))
}

fn run_file(file: &Path) -> Result<(), Failed> {
    let source = Source::read(file)?;
    let mut vm = Vm::new(source.compile()?, source.text.clone());
    vm.open_file = open_file;
    let mut stdout = std::io::stdout().lock();
    loop {
        let step = vm.step();
        // print as the program goes, so a crash or an endless loop still shows
        // what came before it.
        for text in vm.take_output() {
            // this fails when the reader has seen enough, like `| head`.
            stdout.write_all(text.as_bytes()).map_err(|_| Failed)?;
        }
        match step {
            Ok(StepOutcome::Ran) => {}
            Ok(StepOutcome::Halted) => break,
            Err(error) => {
                let _ = stdout.flush();
                return Err(source.fail(vec![error]));
            }
        }
    }
    let _ = stdout.flush();
    for leak in vm.leaks() {
        eprintln!("warning: {leak}");
    }
    Ok(())
}

pub fn check(file: &Path) -> ExitCode {
    exit_code(Source::read(file).and_then(|source| source.check().map(|_| ())))
}

/// write a program's bytecode as a listing, or its AArch64 assembly.
pub fn build(file: &Path, target: Target, output: Option<PathBuf>) -> ExitCode {
    exit_code(build_file(file, target, output))
}

fn build_file(file: &Path, target: Target, output: Option<PathBuf>) -> Result<(), Failed> {
    let source = Source::read(file)?;
    let (extension, text) = match target {
        Target::Bytecode => ("qbc", source.compile()?.disassemble()),
        Target::Arm64 => {
            let assembly = arm64::compile_arm64(&source.check()?);
            ("s", assembly.map_err(|errors| source.fail(errors))?)
        }
    };
    let path = output.unwrap_or_else(|| file.with_extension(extension));
    if let Err(e) = std::fs::write(&path, text) {
        eprintln!("error: cannot write '{}': {e}", path.display());
        return Err(Failed);
    }
    println!("wrote {}", path.display());
    Ok(())
}
