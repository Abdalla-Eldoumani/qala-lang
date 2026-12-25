//! shortens the bytecode of a function. it looks at two instructions next to
//! each other, and there are three things it can do:
//!
//! - `CONST x, POP` goes. nobody wanted that value.
//! - `NOT, JUMP_IF_FALSE` becomes `JUMP_IF_TRUE`, and the other way round.
//! - a `JUMP` to the instruction right after it goes. a `match` ends in one.
//!
//! a pair has to stay when something else jumps to its second half. in
//! `if a && !b`, a false `a` jumps over the `NOT` and lands on the
//! `JUMP_IF_FALSE` behind it, and that one still has to see the false.

use crate::chunk::Chunk;
use crate::opcode::Opcode;
use std::collections::HashSet;

pub fn peephole(chunk: &mut Chunk) {
    let targets: HashSet<usize> = jumps(chunk).into_iter().map(|jump| jump.target).collect();
    let old = std::mem::take(&mut chunk.code);
    let old_lines = std::mem::take(&mut chunk.source_lines);
    // where the instruction that started at each old place is now.
    let mut moved = vec![0; old.len() + 1];
    let mut jumps = Vec::new();
    let mut at = 0;
    while at < old.len() {
        let next = at + size(&old, at);
        let pair = (!targets.contains(&next))
            .then(|| opcode(&old, next))
            .flatten();
        let (op, from, end) = match (opcode(&old, at), pair) {
            (Some(Opcode::Const), Some(Opcode::Pop)) => (None, at, next + 1),
            (Some(Opcode::Not), Some(Opcode::JumpIfFalse)) => {
                (Some(Opcode::JumpIfTrue), next, next + 3)
            }
            (Some(Opcode::Not), Some(Opcode::JumpIfTrue)) => {
                (Some(Opcode::JumpIfFalse), next, next + 3)
            }
            (Some(Opcode::Jump), _) if target(&old, at) == Some(next) => (None, at, next),
            (op, _) => (op, at, next),
        };
        moved[at..end].fill(chunk.code.len());
        if let Some(op) = op {
            if let Some(target) = target(&old, from) {
                jumps.push(Jump {
                    operand: chunk.code.len() + end - from - 2,
                    target,
                });
            }
            chunk.code.push(op as u8);
            chunk.code.extend(&old[from + 1..end]);
            chunk.source_lines.extend(&old_lines[from..end]);
        }
        at = end;
    }
    moved[old.len()] = chunk.code.len();
    // the code only got shorter, so a distance that fitted still does.
    for jump in jumps {
        let offset = moved[jump.target] as isize - (jump.operand + 2) as isize;
        let bytes = (offset as i16).to_le_bytes();
        chunk.code[jump.operand..jump.operand + 2].copy_from_slice(&bytes);
    }
    for local in &mut chunk.locals {
        local.from = moved[local.from];
        local.to = moved[local.to];
    }
}

struct Jump {
    /// the place of the two bytes that say how far it goes.
    operand: usize,
    target: usize,
}

fn jumps(chunk: &Chunk) -> Vec<Jump> {
    let mut found = Vec::new();
    let mut at = 0;
    while at < chunk.code.len() {
        let next = at + size(&chunk.code, at);
        if let Some(target) = target(&chunk.code, at) {
            let operand = next - 2;
            found.push(Jump { operand, target });
        }
        at = next;
    }
    found
}

fn opcode(code: &[u8], at: usize) -> Option<Opcode> {
    code.get(at).copied().and_then(Opcode::from_u8)
}

fn size(code: &[u8], at: usize) -> usize {
    1 + opcode(code, at).map_or(0, |op| op.operand_bytes() as usize)
}

/// where the instruction at `at` can jump to. the distance is always in its last
/// two bytes, and counts from the end of the instruction.
fn target(code: &[u8], at: usize) -> Option<usize> {
    match opcode(code, at)? {
        Opcode::Jump | Opcode::JumpIfFalse | Opcode::JumpIfTrue | Opcode::MatchVariant => {}
        _ => return None,
    }
    let next = at + size(code, at);
    let offset = i16::from_le_bytes([code[next - 2], code[next - 1]]);
    next.checked_add_signed(offset as isize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::Program;
    use crate::codegen::compile_program;
    use crate::lexer::Lexer;
    use crate::parser::Parser;
    use crate::typechecker::check_program;
    use crate::vm::{StepOutcome, Vm};

    fn compile(src: &str) -> Option<Program> {
        let ast = Parser::parse(&Lexer::tokenize(src).ok()?).ok()?;
        let (typed, errors, _) = check_program(&ast, src);
        errors.is_empty().then_some(())?;
        compile_program(&typed, src).ok()
    }

    /// the opcodes of `main`, before and after.
    fn both(src: &str) -> [Vec<&'static str>; 2] {
        let mut program = compile(src).expect("compiles");
        let main = program.main.expect("a main");
        let names = |chunk: &Chunk| {
            let mut names = Vec::new();
            let mut at = 0;
            while let Some(op) = opcode(&chunk.code, at) {
                names.push(op.name());
                at += size(&chunk.code, at);
            }
            names
        };
        let before = names(&program.chunks[main]);
        program.optimize();
        [before, names(&program.chunks[main])]
    }

    #[test]
    fn a_not_in_front_of_a_jump_becomes_the_other_jump() {
        let [before, after] = both("fn main() { let a = len(\"\") == 0 if !a { println(\"x\") } }");
        assert!(before.windows(2).any(|w| w == ["NOT", "JUMP_IF_FALSE"]));
        assert!(!after.contains(&"NOT"));
        assert_eq!(after.len(), before.len() - 1);
    }

    #[test]
    fn a_not_that_a_jump_skips_stays() {
        let [before, after] =
            both("fn main() { let a = len(\"\") == 0 if a && !a { println(\"x\") } }");
        assert_eq!(before, after);
    }

    #[test]
    fn a_match_loses_the_jump_at_its_end() {
        let [before, after] = both("fn main() { let a = match len(\"\") { 0 => 5, _ => 6 } }");
        let count = |names: &[&str]| names.iter().filter(|name| **name == "JUMP").count();
        assert_eq!((count(&before), count(&after)), (2, 1));
    }

    #[test]
    fn the_shorter_code_does_the_same() {
        let programs = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/programs");
        let mut shorter = 0;
        for entry in std::fs::read_dir(programs).expect("a folder") {
            let path = entry.expect("a file").path();
            let Ok(src) = std::fs::read_to_string(&path) else {
                continue;
            };
            let Some(plain) = compile(&src) else {
                continue;
            };
            let mut optimized = plain.clone();
            optimized.optimize();
            let bytes = |program: &Program| -> usize {
                program.chunks.iter().map(|chunk| chunk.code.len()).sum()
            };
            shorter += usize::from(bytes(&optimized) < bytes(&plain));
            // `None` for the few that run for long.
            let run = |program: Program| {
                let mut vm = Vm::new(program, src.clone());
                let mut result = Ok(StepOutcome::Ran);
                for _ in 0..200_000 {
                    result = vm.step();
                    if result != Ok(StepOutcome::Ran) {
                        break;
                    }
                }
                let error = result.map_err(|e| e.message());
                (error != Ok(StepOutcome::Ran)).then(|| (vm.take_output(), error))
            };
            if let Some(expected) = run(plain) {
                assert_eq!(run(optimized), Some(expected), "{}", path.display());
            }
        }
        assert!(shorter > 0, "nothing got shorter");
    }
}
