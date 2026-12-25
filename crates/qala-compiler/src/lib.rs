//! the Qala compiler and its bytecode VM.
//!
//! source text goes through `lexer`, `parser` and `typechecker`, which has the
//! help of `effects`. the checked tree then goes to `codegen` and `optimizer`
//! for the `vm`, or to `arm64` for AArch64 assembly. `wasm` is the way in for the
//! browser playground, and `diagnostics` is what errors look like.

pub mod arm64;
pub mod ast;
pub mod chunk;
pub mod codegen;
pub mod diagnostics;
pub mod effects;
pub mod errors;
pub mod lexer;
pub mod opcode;
pub mod optimizer;
pub mod parser;
pub mod span;
pub mod stdlib;
pub mod token;
pub mod typechecker;
pub mod typed_ast;
pub mod types;
pub mod value;
pub mod vm;
pub mod wasm;
