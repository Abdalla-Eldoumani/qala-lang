//! makes up random programs and runs each one three ways: on the VM, as AArch64
//! machine code under QEMU, and by walking the made-up program itself, which
//! shares no code with the compiler. all three have to print the same.
//!
//! ```text
//! cargo run --example agree              300 programs
//! cargo run --example agree -- 1000 7    1000 programs, starting at seed 7
//! ```
//!
//! without `aarch64-linux-gnu-gcc` and `qemu-aarch64` it leaves AArch64 out.

use qala_compiler::lexer::Lexer;
use qala_compiler::parser::Parser;
use qala_compiler::typechecker::check_program;
use qala_compiler::typed_ast::TypedAst;
use qala_compiler::vm::Vm;
use qala_compiler::{arm64, codegen};
use std::fmt::Write as _;
use std::path::Path;
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicU64, Ordering};

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1).map(|arg| arg.parse::<u64>());
    let count = args.next().and_then(Result::ok).unwrap_or(300);
    let first = args.next().and_then(Result::ok).unwrap_or(1);
    let has_arm = ["aarch64-linux-gnu-gcc", "qemu-aarch64"]
        .iter()
        .all(|tool| Command::new(tool).arg("--version").output().is_ok());
    if !has_arm {
        println!("no aarch64-linux-gnu-gcc and qemu-aarch64 here, so this only checks the VM");
    }
    let work = std::env::temp_dir().join(format!("qala-agree-{}", std::process::id()));
    std::fs::create_dir_all(&work).expect("a folder for the assembly");

    let next = AtomicU64::new(first);
    let disagree = AtomicU64::new(0);
    let stopped = AtomicU64::new(0);
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let seed = next.fetch_add(1, Ordering::Relaxed);
                    if seed >= first + count {
                        return;
                    }
                    let program = make_up(seed);
                    let expected = program.answer.clone();
                    stopped.fetch_add(u64::from(expected.error.is_some()), Ordering::Relaxed);
                    let mut answers = vec![("the VM", on_the_vm(&program.source))];
                    if has_arm && !program.vm_only {
                        let file = work.join(format!("{seed}"));
                        answers.push(("AArch64", on_arm(&program.source, &file)));
                    }
                    for (who, answer) in answers {
                        if answer != Ok(expected.clone()) {
                            disagree.fetch_add(1, Ordering::Relaxed);
                            println!("seed {seed}, {who}:\n{}", program.source);
                            println!("should be {expected:?}\nbut is    {answer:?}\n");
                        }
                    }
                }
            });
        }
    });
    let _ = std::fs::remove_dir_all(&work);
    let (disagree, stopped) = (disagree.into_inner(), stopped.into_inner());
    println!(
        "{} of {count} programs agree. {stopped} of them stop with an error, as they should.",
        count - disagree.min(count)
    );
    ExitCode::from(u8::from(disagree > 0))
}

/// what a program prints, and the error it stops with.
#[derive(Debug, Clone, PartialEq, Default)]
struct Answer {
    printed: String,
    error: Option<String>,
}

fn check(source: &str) -> Result<TypedAst, String> {
    let tokens = Lexer::tokenize(source).map_err(|e| e.message())?;
    let ast = Parser::parse(&tokens).map_err(|e| e.message())?;
    let (typed, errors, _) = check_program(&ast, source);
    match errors.first() {
        None => Ok(typed),
        Some(error) => Err(error.message()),
    }
}

fn on_the_vm(source: &str) -> Result<Answer, String> {
    let program = codegen::compile_program(&check(source)?, source);
    let mut program = program.map_err(|errors| errors[0].message())?;
    program.optimize();
    let mut vm = Vm::new(program, source.to_string());
    let result = vm.run();
    Ok(Answer {
        printed: vm.take_output().concat(),
        error: result.err().map(|e| e.message()),
    })
}

fn on_arm(source: &str, file: &Path) -> Result<Answer, String> {
    let assembly = arm64::compile_arm64(&check(source)?);
    let assembly = assembly.map_err(|errors| errors[0].message())?;
    let listing = file.with_extension("s");
    std::fs::write(&listing, assembly).map_err(|e| e.to_string())?;
    let mut gcc = Command::new("aarch64-linux-gnu-gcc");
    let built = gcc
        .arg("-static")
        .arg(&listing)
        .arg("-o")
        .arg(file)
        .output();
    let built = built.map_err(|e| e.to_string())?;
    if !built.status.success() {
        return Err(String::from_utf8_lossy(&built.stderr).into_owned());
    }
    let ran = Command::new("qemu-aarch64").arg(file).output();
    let ran = ran.map_err(|e| e.to_string())?;
    for file in [&listing, file] {
        let _ = std::fs::remove_file(file);
    }
    let error = String::from_utf8_lossy(&ran.stderr).into_owned();
    let answer = Answer {
        printed: String::from_utf8_lossy(&ran.stdout).into_owned(),
        error: error
            .strip_prefix("error: ")
            .map(|message| message.trim_end().to_string()),
    };
    match ran.status.code() {
        Some(code) if code == i32::from(answer.error.is_some()) => Ok(answer),
        _ => Err(format!("{:?} {error}", ran.status)),
    }
}

// ---- made-up programs ------------------------------------------------------

enum Expr {
    Int(i64),
    Bool(bool),
    Var(String),
    Not(Box<Expr>),
    Neg(Box<Expr>),
    Op(&'static str, Box<Expr>, Box<Expr>),
    Call(usize, Vec<Expr>),
    /// `{ let name = value; rest }`
    Block(String, Box<Expr>, Box<Expr>),
    /// numbers to compare with, and what to do for all others.
    Match(Box<Expr>, Vec<(i64, Expr)>, Box<Expr>),
}

impl Expr {
    /// whether it is made of nothing but literals.
    fn is_constant(&self) -> bool {
        match self {
            Expr::Int(_) | Expr::Bool(_) => true,
            Expr::Not(value) | Expr::Neg(value) => value.is_constant(),
            Expr::Op(_, left, right) => left.is_constant() && right.is_constant(),
            _ => false,
        }
    }
}

enum Stmt {
    Let(String, Expr),
    Print(Vec<Expr>),
    DeferPrint(Expr),
    If(Expr, Vec<Stmt>, Vec<Stmt>),
    For {
        name: String,
        from: Expr,
        to: Expr,
        inclusive: bool,
        body: Vec<Stmt>,
    },
    /// a loop that ends itself: `while true { ... break }`
    Once(Vec<Stmt>),
    Break,
    Continue,
    Return(Expr),
}

struct Function {
    params: Vec<String>,
    body: Vec<Stmt>,
    result: Expr,
}

struct MadeUp {
    source: String,
    answer: Answer,
    vm_only: bool,
}

/// the program for a seed. some would run for too long, and then the next try
/// takes over.
fn make_up(seed: u64) -> MadeUp {
    let mut random = Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    loop {
        let vm_only = random.below(3) == 0;
        let mut maker = Maker {
            random: Random(random.next() | 1),
            vm_only,
            functions: Vec::new(),
            names: Vec::new(),
            loops: 0,
        };
        for _ in 0..1 + maker.random.below(4) {
            let function = maker.function();
            maker.functions.push(function);
        }
        let main = maker.function();
        let functions = maker.functions;
        let mut walk = Walk {
            functions: &functions,
            printed: String::new(),
            steps: 0,
        };
        let args = main.params.iter().map(|_| 3).collect();
        let result = walk.call(&main, args);
        let error = match result {
            Err(Stop::TooLong) => continue,
            Err(Stop::Error(message)) => Some(message.to_string()),
            _ => None,
        };
        let printed = walk.printed;
        return MadeUp {
            source: write(&functions, &main),
            answer: Answer { printed, error },
            vm_only,
        };
    }
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        (self.next() >> 16) % n
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len() as u64) as usize]
    }
}

struct Maker {
    random: Random,
    /// may use things the ARM64 backend can't do.
    vm_only: bool,
    functions: Vec<Function>,
    /// what is in scope: a name, and whether it is a bool.
    names: Vec<(String, bool)>,
    loops: usize,
}

impl Maker {
    fn function(&mut self) -> Function {
        self.names.clear();
        self.loops = 0;
        let params: Vec<String> = (0..self.random.below(4)).map(|_| self.name()).collect();
        let mut params: Vec<String> = params.into_iter().collect();
        params.sort();
        params.dedup();
        self.names = params.iter().map(|name| (name.clone(), false)).collect();
        // the result can see what the body declares.
        let body = self.open_stmts(3);
        let result = self.int(3);
        Function {
            params,
            body,
            result,
        }
    }

    /// there are only a few names, so that they hide each other all the time.
    fn name(&mut self) -> String {
        self.random
            .pick(&["a", "b", "c", "n", "x0", "len"])
            .to_string()
    }

    fn stmts(&mut self, depth: u64) -> Vec<Stmt> {
        let outside = self.names.len();
        let stmts = self.open_stmts(depth);
        self.names.truncate(outside);
        stmts
    }

    fn open_stmts(&mut self, depth: u64) -> Vec<Stmt> {
        let count = 1 + self.random.below(4);
        let mut stmts = Vec::new();
        for _ in 0..count {
            stmts.push(self.stmt(depth));
        }
        // nothing may come after these.
        match self.random.below(12) {
            0 if self.loops > 0 => stmts.push(Stmt::Break),
            1 if self.loops > 0 => stmts.push(Stmt::Continue),
            2 if depth < 3 => stmts.push(Stmt::Return(self.int(2))),
            _ => {}
        }
        stmts
    }

    fn stmt(&mut self, depth: u64) -> Stmt {
        let kind = if depth == 0 { 6 } else { 11 };
        match self.random.below(kind) {
            0..=2 => {
                let is_bool = self.random.below(4) == 0;
                let value = if is_bool { self.bool(3) } else { self.int(3) };
                let name = self.name();
                self.names.push((name.clone(), is_bool));
                Stmt::Let(name, value)
            }
            3 if self.vm_only => Stmt::DeferPrint(self.int(1)),
            3..=5 => {
                let count = 1 + self.random.below(9);
                let value = |maker: &mut Self| match maker.random.below(4) {
                    0 => maker.bool(2),
                    _ => maker.int(2),
                };
                Stmt::Print((0..count).map(|_| value(self)).collect())
            }
            6..=8 => {
                let condition = self.bool(3);
                let then = self.stmts(depth - 1);
                let otherwise = match self.random.below(2) {
                    0 => Vec::new(),
                    _ => self.stmts(depth - 1),
                };
                Stmt::If(condition, then, otherwise)
            }
            9 => {
                self.loops += 1;
                let mut body = self.stmts(depth - 1);
                self.loops -= 1;
                if !matches!(
                    body.last(),
                    Some(Stmt::Break | Stmt::Continue | Stmt::Return(_))
                ) {
                    body.push(Stmt::Break);
                }
                Stmt::Once(body)
            }
            _ => {
                let from = self.int(1);
                let to = match self.random.below(3) {
                    0 => self.int(1),
                    _ => Expr::Int(self.random.below(6) as i64),
                };
                let name = self.name();
                self.names.push((name.clone(), false));
                self.loops += 1;
                let body = self.stmts(depth - 1);
                self.loops -= 1;
                self.names.pop();
                Stmt::For {
                    name,
                    from,
                    to,
                    inclusive: self.random.below(2) == 0,
                    body,
                }
            }
        }
    }

    fn variable(&mut self, is_bool: bool) -> Option<Expr> {
        // the last one with a name is the only one that counts.
        let visible: Vec<&String> = self
            .names
            .iter()
            .enumerate()
            .filter(|(at, (name, kind))| {
                *kind == is_bool && !self.names[at + 1..].iter().any(|(n, _)| n == name)
            })
            .map(|(_, (name, _))| name)
            .collect();
        if visible.is_empty() {
            return None;
        }
        let at = self.random.below(visible.len() as u64) as usize;
        Some(Expr::Var(visible[at].clone()))
    }

    fn int(&mut self, depth: u64) -> Expr {
        let expr = self.any_int(depth);
        // the compiler works out what it can, and an overflow there is an error
        // before the program ever runs.
        let mut walk = Walk {
            functions: &[],
            printed: String::new(),
            steps: 0,
        };
        if expr.is_constant()
            && let Err(Stop::Error("integer overflow")) = walk.int(&expr, &mut Vec::new())
        {
            return Expr::Int(7);
        }
        expr
    }

    fn any_int(&mut self, depth: u64) -> Expr {
        let kind = if depth == 0 { 4 } else { 12 };
        match self.random.below(kind) {
            0 => Expr::Int(self.random.below(10) as i64),
            1 => match self.random.below(24) {
                0 => Expr::Int(i64::MAX - self.random.below(3) as i64),
                1 => Expr::Int(self.random.below(1 << 50) as i64),
                _ => Expr::Int(self.random.below(100) as i64),
            },
            2 | 3 => match self.variable(false) {
                Some(variable) => variable,
                None => Expr::Int(1),
            },
            4 => Expr::Neg(Box::new(self.int(depth - 1))),
            5 if !self.functions.is_empty() => {
                let at = self.random.below(self.functions.len() as u64) as usize;
                let count = self.functions[at].params.len();
                Expr::Call(at, (0..count).map(|_| self.int(depth - 1)).collect())
            }
            6 => {
                let value = Box::new(self.int(depth - 1));
                let name = self.name();
                self.names.push((name.clone(), false));
                let rest = Box::new(self.int(depth - 1));
                self.names.pop();
                Expr::Block(name, value, rest)
            }
            7 if self.vm_only => {
                let value = Box::new(self.int(depth - 1));
                let arms = (0..1 + self.random.below(3))
                    .map(|n| (n as i64 * 2 - 1, self.int(depth - 1)))
                    .collect();
                Expr::Match(value, arms, Box::new(self.int(depth - 1)))
            }
            _ => {
                let op = self.random.pick(&["+", "+", "-", "-", "*", "/", "%"]);
                self.op(op, false, depth)
            }
        }
    }

    fn bool(&mut self, depth: u64) -> Expr {
        let kind = if depth == 0 { 3 } else { 10 };
        match self.random.below(kind) {
            0 => Expr::Bool(self.random.below(2) == 0),
            1 | 2 => match self.variable(true) {
                Some(variable) => variable,
                None => Expr::Bool(true),
            },
            3 | 4 => Expr::Not(Box::new(self.bool(depth - 1))),
            5 | 6 => {
                let op = self.random.pick(&["&&", "||", "==", "!="]);
                self.op(op, true, depth)
            }
            _ => {
                let op = self.random.pick(&["==", "!=", "<", "<=", ">", ">="]);
                self.op(op, false, depth)
            }
        }
    }

    fn op(&mut self, op: &'static str, of_bools: bool, depth: u64) -> Expr {
        let mut side = || {
            Box::new(match of_bools {
                true => self.bool(depth - 1),
                false => self.int(depth - 1),
            })
        };
        let (left, mut right) = (side(), side());
        // most divisors are fine, or hardly a program would get to its end.
        if matches!(op, "/" | "%") && self.random.below(8) > 0 {
            right = Box::new(Expr::Int(1 + self.random.below(9) as i64));
        }
        Expr::Op(op, left, right)
    }
}

// ---- the answer ------------------------------------------------------------

/// why a function doesn't just go on.
enum Stop {
    Break,
    Continue,
    Return(i128),
    Error(&'static str),
    TooLong,
}

/// a bool is 0 or 1 here, and numbers are wide enough to never overflow
/// themselves.
struct Walk<'a> {
    functions: &'a [Function],
    printed: String,
    steps: u64,
}

type Names = Vec<(String, i128, bool)>;

impl Walk<'_> {
    fn call(&mut self, function: &Function, args: Vec<i128>) -> Result<i128, Stop> {
        let mut names: Names = function
            .params
            .iter()
            .zip(args)
            .map(|(name, value)| (name.clone(), value, false))
            .collect();
        let mut deferred = Vec::new();
        let ran = self
            .stmts(&function.body, &mut names, &mut deferred)
            .and_then(|()| self.int(&function.result, &mut names));
        let result = match ran {
            Err(Stop::Return(value)) => Ok(value),
            other => other,
        };
        self.leave(deferred, result)
    }

    /// run what a block put off, last one first. an error ends everything at
    /// once, and nothing else runs.
    fn leave<T>(&mut self, deferred: Vec<(&Expr, Names)>, how: Result<T, Stop>) -> Result<T, Stop> {
        if matches!(how, Err(Stop::Error(_) | Stop::TooLong)) {
            return how;
        }
        for (value, mut names) in deferred.into_iter().rev() {
            let value = self.int(value, &mut names)?;
            let _ = writeln!(self.printed, "later {value}");
        }
        how
    }

    fn block(&mut self, stmts: &[Stmt], names: &mut Names) -> Result<(), Stop> {
        let outside = names.len();
        let mut deferred = Vec::new();
        let how = self.stmts(stmts, names, &mut deferred);
        names.truncate(outside);
        self.leave(deferred, how)
    }

    fn stmts<'s>(
        &mut self,
        stmts: &'s [Stmt],
        names: &mut Names,
        deferred: &mut Vec<(&'s Expr, Names)>,
    ) -> Result<(), Stop> {
        for stmt in stmts {
            match stmt {
                Stmt::Let(name, value) => {
                    let is_bool = is_bool(value, names);
                    let value = self.int(value, names)?;
                    names.push((name.clone(), value, is_bool));
                }
                Stmt::Print(values) => {
                    let mut line = String::new();
                    for value in values {
                        let is_bool = is_bool(value, names);
                        let value = self.int(value, names)?;
                        let _ = match is_bool {
                            true => write!(line, "{} ", value == 1),
                            false => write!(line, "{value} "),
                        };
                    }
                    self.printed.push_str(&line);
                    self.printed.push('\n');
                }
                Stmt::DeferPrint(value) => deferred.push((value, names.clone())),
                Stmt::If(condition, then, otherwise) => {
                    let branch = match self.int(condition, names)? {
                        1 => then,
                        _ => otherwise,
                    };
                    self.block(branch, names)?;
                }
                Stmt::For {
                    name,
                    from,
                    to,
                    inclusive,
                    body,
                } => {
                    let from = self.int(from, names)?;
                    let to = self.int(to, names)? + i128::from(*inclusive);
                    let mut at = from;
                    while at < to {
                        names.push((name.clone(), at, false));
                        let how = self.block(body, names);
                        names.pop();
                        match how {
                            Err(Stop::Break) => break,
                            Ok(()) | Err(Stop::Continue) => at += 1,
                            Err(other) => return Err(other),
                        }
                    }
                }
                Stmt::Once(body) => loop {
                    match self.block(body, names) {
                        Err(Stop::Break) => break,
                        Ok(()) | Err(Stop::Continue) => {}
                        Err(other) => return Err(other),
                    }
                },
                Stmt::Break => return Err(Stop::Break),
                Stmt::Continue => return Err(Stop::Continue),
                Stmt::Return(value) => return Err(Stop::Return(self.int(value, names)?)),
            }
            self.step()?;
        }
        Ok(())
    }

    fn step(&mut self) -> Result<(), Stop> {
        self.steps += 1;
        match self.steps {
            0..20_000 => Ok(()),
            _ => Err(Stop::TooLong),
        }
    }

    fn int(&mut self, expr: &Expr, names: &mut Names) -> Result<i128, Stop> {
        self.step()?;
        let fits = |n: i128| match i64::try_from(n) {
            Ok(_) => Ok(n),
            Err(_) => Err(Stop::Error("integer overflow")),
        };
        match expr {
            Expr::Int(n) => Ok(i128::from(*n)),
            Expr::Bool(b) => Ok(i128::from(*b)),
            Expr::Var(name) => {
                let found = names.iter().rev().find(|(n, ..)| n == name);
                Ok(found.expect("a name that is in scope").1)
            }
            Expr::Not(value) => Ok(1 - self.int(value, names)?),
            Expr::Neg(value) => fits(-self.int(value, names)?),
            Expr::Op("&&", left, right) => match self.int(left, names)? {
                0 => Ok(0),
                _ => self.int(right, names),
            },
            Expr::Op("||", left, right) => match self.int(left, names)? {
                0 => self.int(right, names),
                _ => Ok(1),
            },
            Expr::Op(op, left, right) => {
                let (a, b) = (self.int(left, names)?, self.int(right, names)?);
                match *op {
                    "+" => fits(a + b),
                    "-" => fits(a - b),
                    "*" => fits(a * b),
                    "/" if b == 0 => Err(Stop::Error("division by zero")),
                    "/" => fits(a / b),
                    "%" if b == 0 => Err(Stop::Error("modulo by zero")),
                    // the machine divides first, and that is what doesn't fit.
                    "%" => fits(a / b).map(|_| a % b),
                    "==" => Ok(i128::from(a == b)),
                    "!=" => Ok(i128::from(a != b)),
                    "<" => Ok(i128::from(a < b)),
                    "<=" => Ok(i128::from(a <= b)),
                    ">" => Ok(i128::from(a > b)),
                    _ => Ok(i128::from(a >= b)),
                }
            }
            Expr::Call(at, args) => {
                let mut values = Vec::new();
                for arg in args {
                    values.push(self.int(arg, names)?);
                }
                let functions = self.functions;
                self.call(&functions[*at], values)
            }
            Expr::Block(name, value, rest) => {
                let value = self.int(value, names)?;
                names.push((name.clone(), value, false));
                let rest = self.int(rest, names);
                names.pop();
                rest
            }
            Expr::Match(value, arms, otherwise) => {
                let value = self.int(value, names)?;
                let arm = arms.iter().find(|(n, _)| i128::from(*n) == value);
                self.int(arm.map_or(otherwise, |(_, body)| body), names)
            }
        }
    }
}

fn is_bool(expr: &Expr, names: &Names) -> bool {
    match expr {
        Expr::Bool(_) | Expr::Not(_) => true,
        Expr::Op(op, ..) => !["+", "-", "*", "/", "%"].contains(op),
        Expr::Var(name) => names
            .iter()
            .rev()
            .find(|(n, ..)| n == name)
            .is_some_and(|(_, _, is_bool)| *is_bool),
        _ => false,
    }
}

// ---- writing it down -------------------------------------------------------

fn write(functions: &[Function], main: &Function) -> String {
    let mut out = String::new();
    for (at, function) in functions.iter().chain([main]).enumerate() {
        let params: Vec<String> = function
            .params
            .iter()
            .map(|p| format!("{p}: i64"))
            .collect();
        let _ = writeln!(out, "fn f{at}({}) -> i64 {{", params.join(", "));
        write_stmts(&function.body, 1, &mut out);
        let _ = writeln!(out, "    return {}\n}}", text(&function.result, 0));
    }
    // the last function gets a 3 for each argument, and `main` calls it.
    let args = vec!["3"; main.params.len()].join(", ");
    let _ = writeln!(
        out,
        "fn main() {{\n    let _ = f{}({args})\n}}",
        functions.len()
    );
    out
}

fn write_stmts(stmts: &[Stmt], depth: usize, out: &mut String) {
    let pad = "    ".repeat(depth);
    for stmt in stmts {
        let _ = match stmt {
            Stmt::Let(name, value) => writeln!(out, "{pad}let {name} = {}", text(value, 0)),
            Stmt::Print(values) => {
                let holes: String = values
                    .iter()
                    .map(|value| format!("{{{}}} ", text(value, 0)))
                    .collect();
                writeln!(out, "{pad}println(\"{holes}\")")
            }
            Stmt::DeferPrint(value) => {
                writeln!(out, "{pad}defer println(\"later {{{}}}\")", text(value, 0))
            }
            Stmt::If(condition, then, otherwise) => {
                let _ = writeln!(out, "{pad}if {} {{", text(condition, 0));
                write_stmts(then, depth + 1, out);
                if !otherwise.is_empty() {
                    let _ = writeln!(out, "{pad}}} else {{");
                    write_stmts(otherwise, depth + 1, out);
                }
                writeln!(out, "{pad}}}")
            }
            Stmt::For {
                name,
                from,
                to,
                inclusive,
                body,
            } => {
                let dots = if *inclusive { "..=" } else { ".." };
                let (from, to) = (text(from, 9), text(to, 9));
                let _ = writeln!(out, "{pad}for {name} in {from}{dots}{to} {{");
                write_stmts(body, depth + 1, out);
                writeln!(out, "{pad}}}")
            }
            Stmt::Once(body) => {
                let _ = writeln!(out, "{pad}while true {{");
                write_stmts(body, depth + 1, out);
                writeln!(out, "{pad}}}")
            }
            Stmt::Break => writeln!(out, "{pad}break"),
            Stmt::Continue => writeln!(out, "{pad}continue"),
            Stmt::Return(value) => writeln!(out, "{pad}return {}", text(value, 0)),
        };
    }
}

/// an expression as source, with parentheses only where something that binds
/// tighter than `around` is needed. so the parser has to get precedence right.
fn text(expr: &Expr, around: u8) -> String {
    let (binds, text) = match expr {
        Expr::Int(n) => (9, n.to_string()),
        Expr::Bool(b) => (9, b.to_string()),
        Expr::Var(name) => (9, name.clone()),
        Expr::Not(value) => (7, format!("!{}", text(value, 7))),
        Expr::Neg(value) => (7, format!("-{}", text(value, 7))),
        Expr::Op(op, left, right) => {
            let binds = match *op {
                "||" => 1,
                "&&" => 2,
                "==" | "!=" => 3,
                "<" | "<=" | ">" | ">=" => 4,
                "+" | "-" => 5,
                _ => 6,
            };
            // comparing a comparison needs parentheses on both sides.
            let left_binds = if matches!(binds, 3 | 4) { 5 } else { binds };
            let left = text(left, left_binds);
            let right_binds = if matches!(binds, 3 | 4) { 5 } else { binds + 1 };
            (binds, format!("{left} {op} {}", text(right, right_binds)))
        }
        Expr::Call(at, args) => {
            let args: Vec<String> = args.iter().map(|arg| text(arg, 0)).collect();
            (9, format!("f{at}({})", args.join(", ")))
        }
        Expr::Block(name, value, rest) => {
            let (value, rest) = (text(value, 0), text(rest, 0));
            (0, format!("{{ let {name} = {value}; {rest} }}"))
        }
        Expr::Match(value, arms, otherwise) => {
            let mut arms: String = arms
                .iter()
                .map(|(n, body)| format!("{n} => {}, ", text(body, 0)))
                .collect();
            let _ = write!(arms, "_ => {}", text(otherwise, 0));
            (0, format!("match {} {{ {arms} }}", text(value, 9)))
        }
    };
    if binds < around || binds == 0 && around > 0 {
        format!("({text})")
    } else {
        text
    }
}
