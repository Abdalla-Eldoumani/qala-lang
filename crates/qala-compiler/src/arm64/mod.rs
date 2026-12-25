//! turns the checked tree into AArch64 assembly for Linux. it assembles with
//! `aarch64-linux-gnu-gcc -static`.
//!
//! this backend knows `i64`, `bool`, functions, loops and printing. anything
//! else is a compile error that names what is missing. it always takes the short
//! way: an expression leaves its value in `x0`, and a value that has to wait goes
//! into a slot of the function's stack frame. so nothing is in a register when a
//! call comes, and there is nothing to save.
//!
//! a program has to do the same here as on the VM. that is why integer overflow
//! and a zero divisor stop it, with the message the VM has for them.

mod expr;
mod print;
mod stmt;

use crate::errors::QalaError;
use crate::span::Span;
use crate::typed_ast::{TypedAst, TypedFnDecl, TypedItem};
use crate::types::QalaType;

/// a slot further away than this doesn't fit in an `ldr` or a `str`.
const MAX_FRAME: usize = 32_752;

/// the assembly for a program, or everything in it that this backend can't do.
pub fn compile_arm64(ast: &TypedAst) -> Result<String, Vec<QalaError>> {
    let mut backend = Backend::default();
    let mut errors = Vec::new();
    for item in ast {
        if let TypedItem::Fn(decl) = item {
            errors.extend(backend.function(decl).err());
        }
    }
    if errors.is_empty() {
        return Ok(backend.finish());
    }
    errors.sort_by_key(|e| (e.span().start, e.span().len));
    Err(errors)
}

#[derive(Default)]
struct Backend {
    /// the functions that are done.
    text: String,
    /// every string the program needs. a string's place is part of its label.
    strings: Vec<String>,
    /// for labels that have to be different from all others.
    labels: usize,
    /// the ways to stop that some function jumps to.
    stops: Vec<Stop>,
    at: Function,
}

/// what is known in the middle of a function.
#[derive(Default)]
struct Function {
    name: String,
    /// the instructions so far. the ones that make room on the stack are written
    /// last, when it is clear how much room that is.
    code: String,
    scopes: Vec<Scope>,
    loops: Vec<Loop>,
    slots: usize,
    most_slots: usize,
}

struct Scope {
    names: Vec<(String, usize)>,
    /// how many slots were taken when it was opened.
    slots: usize,
}

struct Loop {
    continue_at: String,
    end: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stop {
    Overflow,
    DivisionByZero,
    ModuloByZero,
}

impl Stop {
    fn label(self) -> &'static str {
        match self {
            Stop::Overflow => ".Loverflow",
            Stop::DivisionByZero => ".Ldivision_by_zero",
            Stop::ModuloByZero => ".Lmodulo_by_zero",
        }
    }

    fn message(self) -> &'static str {
        match self {
            Stop::Overflow => "error: integer overflow\n",
            Stop::DivisionByZero => "error: division by zero\n",
            Stop::ModuloByZero => "error: modulo by zero\n",
        }
    }
}

impl Backend {
    fn function(&mut self, decl: &TypedFnDecl) -> Result<(), QalaError> {
        check_signature(decl)?;
        self.at = Function {
            name: decl.name.clone(),
            ..Function::default()
        };
        self.open_scope();
        for (n, param) in decl.params.iter().enumerate() {
            let slot = self.claim();
            self.insn(&format!("str     x{n}, [x29, {slot}]"), &param.name);
            self.name(&param.name, slot);
        }
        self.block(&decl.body)?;

        // the frame pointer and the return address take the first 16 bytes. the
        // stack pointer has to stay a multiple of 16.
        let size = (16 + 8 * self.at.most_slots).next_multiple_of(16);
        if size > MAX_FRAME {
            let what = "a function with this many variables";
            return Err(unsupported(decl.span, what));
        }
        let body = std::mem::take(&mut self.at.code);
        let symbol = symbol(&decl.name);
        let is_main = decl.name == "main";
        self.insn(".balign 4", "");
        if is_main {
            self.insn(".global main", "");
        }
        self.insn(&format!(".type   {symbol}, @function"), "");
        self.label(&symbol);
        // one `stp` can move the stack pointer by at most 504 bytes.
        if size <= 504 {
            self.insn(&format!("stp     x29, x30, [sp, -{size}]!"), "");
        } else {
            self.move_sp("sub", size);
            self.insn("stp     x29, x30, [sp]", "");
        }
        self.insn("mov     x29, sp", "");
        self.at.code.push_str(&body);
        self.label(&epilogue(&decl.name));
        if is_main {
            self.insn("mov     x0, 0", "exit code");
        }
        if size <= 504 {
            self.insn(&format!("ldp     x29, x30, [sp], {size}"), "");
        } else {
            self.insn("ldp     x29, x30, [sp]", "");
            self.move_sp("add", size);
        }
        self.insn("ret", "");
        self.text.push('\n');
        self.text.push_str(&self.at.code);
        Ok(())
    }

    /// an instruction has room for twelve bits of a number, or for twelve bits
    /// with twelve zeros behind them.
    fn move_sp(&mut self, op: &str, size: usize) {
        for part in [size & !0xFFF, size & 0xFFF] {
            if part > 0 {
                self.insn(&format!("{op}     sp, sp, {part}"), "");
            }
        }
    }

    // ---- writing assembly --------------------------------------------------

    fn insn(&mut self, insn: &str, comment: &str) {
        self.at.code.push_str("        ");
        self.at.code.push_str(insn);
        if !comment.is_empty() {
            self.at.code.push_str("  // ");
            self.at.code.push_str(comment);
        }
        self.at.code.push('\n');
    }

    fn label(&mut self, label: &str) {
        self.at.code.push_str(label);
        self.at.code.push_str(":\n");
    }

    fn new_label(&mut self, name: &str) -> String {
        self.labels += 1;
        format!(".L{name}_{}", self.labels - 1)
    }

    /// the label of a string in the data section.
    fn string(&mut self, text: &str) -> String {
        let known = self.strings.iter().position(|s| s == text);
        let at = known.unwrap_or_else(|| {
            self.strings.push(text.to_string());
            self.strings.len() - 1
        });
        format!(".Lfmt_{at}")
    }

    /// the label to jump to when the program can't go on.
    fn stop(&mut self, why: Stop) -> &'static str {
        if !self.stops.contains(&why) {
            self.stops.push(why);
        }
        why.label()
    }

    fn finish(mut self) -> String {
        self.at = Function::default();
        for stop in std::mem::take(&mut self.stops) {
            let message = self.string(stop.message());
            self.at.code.push('\n');
            self.label(stop.label());
            self.insn(&format!("ldr     x19, ={message}"), "");
            self.insn("b       .Lstop", "");
        }
        if !self.at.code.is_empty() {
            self.at.code.push('\n');
            self.label(".Lstop");
            // what the program printed comes before the error.
            self.insn("mov     x0, 0", "");
            self.insn("bl      fflush", "");
            self.insn("ldr     x0, =stderr", "");
            self.insn("ldr     x0, [x0]", "");
            self.insn("mov     x1, x19", "");
            self.insn("bl      fprintf", "");
            self.insn("mov     x0, 1", "");
            self.insn("bl      exit", "");
        }
        let mut out = String::new();
        if !self.strings.is_empty() {
            out.push_str("        .data\n");
            for (at, text) in self.strings.iter().enumerate() {
                out.push_str(&format!(".Lfmt_{at}:  .string \"{}\"\n", escape(text)));
            }
            out.push('\n');
        }
        out.push_str("        .text\n");
        out.push_str(&self.text);
        out.push_str(&self.at.code);
        out
    }

    // ---- slots and names ---------------------------------------------------

    /// take the next free slot of the frame. returns how far it is from `x29`.
    fn claim(&mut self) -> usize {
        self.at.slots += 1;
        self.at.most_slots = self.at.most_slots.max(self.at.slots);
        8 + 8 * self.at.slots
    }

    /// give back the last `n` slots.
    fn release(&mut self, n: usize) {
        self.at.slots -= n;
    }

    fn open_scope(&mut self) {
        self.at.scopes.push(Scope {
            names: Vec::new(),
            slots: self.at.slots,
        });
    }

    fn close_scope(&mut self) {
        if let Some(scope) = self.at.scopes.pop() {
            self.at.slots = scope.slots;
        }
    }

    /// let a name mean this slot, until its scope is closed.
    fn name(&mut self, name: &str, slot: usize) {
        if let Some(scope) = self.at.scopes.last_mut() {
            scope.names.push((name.to_string(), slot));
        }
    }

    fn slot_of(&self, name: &str) -> Option<usize> {
        let scopes = self.at.scopes.iter().rev();
        scopes
            .flat_map(|scope| scope.names.iter().rev())
            .find(|(n, _)| n == name)
            .map(|(_, slot)| *slot)
    }
}

fn epilogue(function: &str) -> String {
    format!(".L{function}_epilogue")
}

/// what a function is called in the assembly. a register can't be called, and
/// the C library already has the last few. a dot can't be part of a name in Qala,
/// so the new name is free.
fn symbol(function: &str) -> String {
    let name = function.to_ascii_lowercase();
    let number = name.trim_start_matches(|c| "xwvqdshbzp".contains(c));
    let is_register = name.len() == number.len() + 1
        && !number.is_empty()
        && number.chars().all(|c| c.is_ascii_digit());
    let taken = [
        "sp", "wsp", "xzr", "wzr", "fp", "lr", "ip0", "ip1", "exit", "fflush", "fprintf", "printf",
        "stderr",
    ];
    if is_register || taken.contains(&name.as_str()) {
        format!("{function}.qala")
    } else {
        function.to_string()
    }
}

fn check_signature(decl: &TypedFnDecl) -> Result<(), QalaError> {
    if decl.type_name.is_some() {
        return Err(unsupported(decl.span, "methods"));
    }
    if decl.params.len() > 8 {
        return Err(unsupported(decl.span, "more than 8 parameters"));
    }
    for param in &decl.params {
        if !matches!(param.ty, QalaType::I64 | QalaType::Bool) {
            let what = format!("{} parameters", param.ty.display());
            return Err(unsupported(param.span, &what));
        }
    }
    if !matches!(decl.ret_ty, QalaType::I64 | QalaType::Bool | QalaType::Void) {
        let what = format!("functions that return {}", decl.ret_ty.display());
        return Err(unsupported(decl.span, &what));
    }
    Ok(())
}

fn unsupported(span: Span, what: &str) -> QalaError {
    QalaError::Type {
        span,
        message: format!("the arm64 backend doesn't support {what} yet"),
    }
}

/// text between the quotes of a `.string`.
fn escape(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            c if c.is_ascii_control() => out.push_str(&format!("\\{:03o}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexer::Lexer;
    use crate::parser::Parser;
    use crate::typechecker::check_program;

    fn compile(src: &str) -> Result<String, Vec<String>> {
        let ast = Parser::parse(&Lexer::tokenize(src).expect("lexes")).expect("parses");
        let (typed, errors, _) = check_program(&ast, src);
        assert!(errors.is_empty(), "{errors:?}");
        compile_arm64(&typed).map_err(|errors| errors.iter().map(QalaError::message).collect())
    }

    /// the whole output for one function, to see at a glance what a change does
    /// to it. that the code is right is checked by running it, see
    /// `tests/arm64-roundtrip/verify.sh`.
    #[test]
    fn a_function_as_assembly() {
        let src = "fn sum(n: i64) -> i64 {
            for i in 1..n { println(\"{i}\") }
            return n / 2 + 1
        }";
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/snapshots/arm64.s");
        let expected = std::fs::read_to_string(path).unwrap_or_default();
        let actual = compile(src).expect("compiles");
        assert_eq!(actual, expected.replace("\r\n", "\n"));
    }

    #[test]
    fn what_is_missing_is_named() {
        for (src, what) in [
            ("fn f() { let x = 1.5 }", "floats"),
            ("fn f() { let s = \"hi\" }", "strings"),
            ("fn f() { let b = b'a' }", "bytes"),
            ("fn f() { let a = [1, 2, 3] }", "arrays"),
            ("fn f() { let t = (1, 2) }", "tuples"),
            ("fn f() { let x = Some(1) }", "enums"),
            (
                "fn f() { for x in [1] { } }",
                "loops over anything but a range",
            ),
            ("fn f(n: i64) -> i64 { match n { _ => 0 } }", "`match`"),
            ("fn f() -> i64 { comptime 1 + 1 }", "`comptime`"),
            ("fn f() { defer f() }", "`defer`"),
            ("fn f() -> i64 { len(\"a\") }", "`len`"),
            ("fn f() { let g = f g() }", "functions as values"),
            ("fn f(x: f64) { }", "f64 parameters"),
            ("fn f() -> str { \"a\" }", "functions that return str"),
            ("struct P { x: i64 } fn P.x(self) { }", "methods"),
            ("fn f() { println(\"{1.5}\") }", "f64 values in a string"),
        ] {
            let errors = compile(src).expect_err(src);
            let expected = format!("the arm64 backend doesn't support {what} yet");
            assert_eq!(errors, [expected], "{src}");
        }
    }

    #[test]
    fn every_function_that_does_not_fit_is_reported() {
        let src = "fn a() { let x = 1.5 } fn b() { let x = 2.5 }";
        assert_eq!(compile(src).expect_err("two errors").len(), 2);
    }

    #[test]
    fn a_name_the_assembler_knows_gets_a_new_one() {
        for name in ["x0", "w30", "sp", "LR", "printf", "exit"] {
            assert_eq!(symbol(name), format!("{name}.qala"));
        }
        for name in ["main", "x", "x_0", "x0y", "add", "fib2", "total"] {
            assert_eq!(symbol(name), name);
        }
    }
}
