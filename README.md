# Qala

[![CI](https://github.com/Abdalla-Eldoumani/qala-lang/actions/workflows/ci.yml/badge.svg)](https://github.com/Abdalla-Eldoumani/qala-lang/actions/workflows/ci.yml)
[![crates.io: qala-cli](https://img.shields.io/crates/v/qala-cli?label=qala-cli)](https://crates.io/crates/qala-cli)
[![crates.io: qala-compiler](https://img.shields.io/crates/v/qala-compiler?label=qala-compiler)](https://crates.io/crates/qala-compiler)

A small, statically typed programming language. A function says whether it is
pure or does I/O, and the compiler checks that it's true. You can
[try it in your browser](https://qala-lang.vercel.app).

![A program in the Qala playground. total says it's pure, and a red line runs from it through tax and note down to the println that makes it untrue.](docs/playground.png)

Qala (قال) is Arabic for "he said", and the compiler holds you to what you say.
If a function is marked `is pure`, it can't print or call anything that does. If
you write `defer close(f)`, the file closes when the scope ends, on every path
out of it.

Haskell can promise the first and Rust can promise the second, but you have to
learn monads or the borrow checker to get there. Qala has neither. You write
`is pure` or `is io` after a function's return type, and `defer` next to whatever
you opened.

It has its own lexer, parser, type checker and virtual machine, all written in
Rust, and it can also compile to ARM64 assembly.

## a taste of Qala

```
fn fibonacci(n: i64) -> i64 is pure {
    if n <= 1 { return n }
    return fibonacci(n - 1) + fibonacci(n - 2)
}

fn main() is io {
    for i in 0..15 {
        println("fib({i}) = {fibonacci(i)}")
    }
}
```

`fibonacci` is marked `is pure`, so it can't print and it can't call anything
that does. It can still fail. Dividing by zero or recursing too deep stops the
program with an error. `main` is marked `is io` because it prints to the console.

This is one of the bundled programs you can open and run in the playground.

## error messages

The compiler shows the line, underlines the problem and suggests a fix:

```
error: pure function `compute` calls io function `println`
  --> main.qala:2:5
   |
2  |       println("debug")
   |       ^^^^^^^^^^^^^^^^
   |
   = note: pure functions cannot call functions with io effects
   = hint: remove the `is pure` annotation, or refactor to remove the io call
```

It isn't enough to look one call deep. If `total` is pure and calls `tax`, and
`tax` calls `note`, and `note` prints, the error is on the call to `tax` and it
says `it gets there through tax -> note -> println`. A function you pass along
is checked the same way, so `map(xs, shout)` in a pure function is an error when
`shout` prints.

Warnings for unused variables, unreachable code and a file nobody closes show
the same way and don't stop the program.

## check it yourself

```bash
cargo run --example agree
```

This makes up 300 random programs and works out what each should print without
touching the compiler. Then it runs each one on the virtual machine and as ARM64
code under QEMU, and compares all three. It prints `300 of 300 programs agree`,
and tells you how many of them stop with an error, because a random program
divides by zero sooner or later. The ARM64 half needs
`sudo apt-get install gcc-aarch64-linux-gnu qemu-user`, and without those two it
checks the virtual machine alone.

`cargo test --workspace` also runs the 41 programs in `tests/programs`, which
sit next to the exact output they have to give. `effects_hide_nowhere.qala` is
the one to read first. It tries to get a print past the compiler through every
place a function value can go.

## install

```bash
cargo install --git https://github.com/Abdalla-Eldoumani/qala-lang qala-cli
qala --help
```

That builds this version. crates.io and the
[releases page](https://github.com/Abdalla-Eldoumani/qala-lang/releases/latest)
have 0.1.1, which is older and misses holes in the purity check that are closed
here. The release has a ready-made `qala` for Linux, macOS and Windows.

`qala` is a command-line tool, not a desktop application. Run it from a
terminal:

```bash
qala --help        # list every subcommand
qala repl          # open the interactive shell
qala run f.qala    # compile and run a program
qala check f.qala  # type-check without running
```

On Windows, double-clicking `qala.exe` opens a console that closes
immediately, because the binary expects a subcommand and prints its help
to a terminal that disappears. Open Command Prompt or PowerShell first
and run `qala` from there.

## build from source

You will need three toolchains installed:

- **Rust 1.95 or newer.** Install [rustup](https://rustup.rs/) and run
  `rustup default stable`.
- **wasm-pack**, the Rust to WebAssembly toolchain. Once Rust is in place,
  run `cargo install wasm-pack`. There is also a
  [prebuilt installer](https://wasm-bindgen.github.io/wasm-pack/installer/).
- **Node.js 22 or newer.** Download the LTS release from
  [nodejs.org](https://nodejs.org/). npm ships with Node, no separate
  install needed.

Then, from the workspace root:

```bash
cargo test --workspace
wasm-pack build crates/qala-compiler --target web --out-dir ../../playground/lib/wasm
cd playground && npm install && npm run dev
```

Open http://localhost:3000 for the playground.

## what's in it

**Effect annotations.** A function says what it does with `is pure`, `is io`,
`is alloc` or `is panic`, or a list like `is io, panic`. The compiler works out
what it really does from everything it calls and rejects a function that does
more than it says. Leave the words off and the compiler works it out quietly.

**Scope-bound defer.** `defer close(f)` runs when the current scope exits. The
compiler warns if a file is opened without a matching close. `open` reads a real
file when you run a program from the command line, and in the browser, where
there are no files, it hands you an empty one.

**Compile-time evaluation.** `comptime` runs an expression while the program
compiles and puts the answer in as a constant.

**Pipeline operator.** `|>` passes the left value as the first argument to the
right function, so a chain of calls reads from left to right.

**Error handling.** `Result<T, E>` with `?` for propagation and `or` for inline
fallbacks.

**Exhaustive matching.** `match` has to cover every enum variant, and a case can
carry a guard clause.

**Structural interfaces.** If a type has the right methods, it satisfies the
interface, and nobody has to write that down.

**Immutable bindings.** `let` binds a value once. Bindings do not change, and
there is no assignment statement. To get a new value, bind a new name.

**String interpolation.** `{expr}` inside strings evaluates and converts.

**A `qala` CLI.** `run`, `check`, `build` and an interactive `repl`. What a
program prints goes to stdout and errors go to stderr.

**ARM64 backend.** `qala build --target arm64 program.qala` writes assembly that
gcc takes as it is. It covers functions, loops and printing with integers and
bools, which is enough for one of the bundled examples. Strings, floats, `match`
and `defer` get a clear error. Dividing by zero and overflow stop the program
there too, with the same message. You can paste the output into the
[AArch64 playground](https://aarch64-playground.com) and step through it one
instruction at a time.

## how it works

`crates/qala-compiler` is the compiler and the virtual machine, and
`crates/qala-cli` is the `qala` command. The playground loads the compiler as a
WebAssembly module.

A program goes through a hand-written lexer, a recursive-descent parser and a
type checker. Then `effects.rs` follows every call to find out what each
function does. What comes out feeds two backends, bytecode for the virtual
machine and ARM64 assembly.
[docs/how-it-works.md](docs/how-it-works.md) goes into how effects travel through
a chain of calls, why a `defer` is compiled once for every way out, and what a
value looks like in memory.

## what it doesn't do yet

A program is one file, and it can read a file but not write one or read from the
keyboard. There's no assignment, so a running total is a `reduce` or a function
that calls itself. A program can hold 64 MB and go 1,024 calls deep.

## documentation

The Qala language:

- [docs/language-guide.md](docs/language-guide.md) teaches the language from scratch.
- [docs/stdlib-reference.md](docs/stdlib-reference.md) lists every built-in function.
- [docs/language-spec.md](docs/language-spec.md) is the full feature reference with design rationale.

The project:

- [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) covers how to build, test, and contribute.
- [docs/CHANGELOG.md](docs/CHANGELOG.md) is the release history.
- [docs/SECURITY.md](docs/SECURITY.md) is the security policy and disclosure channel.

## license

MIT
