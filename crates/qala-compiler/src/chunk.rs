//! compiled code: a [`Chunk`] of bytecode for each function, and the
//! [`Program`] that holds them with the names their operands stand for.

use crate::errors::QalaError;
use crate::opcode::{Opcode, STDLIB_FN_BASE};
use crate::span::Span;
use crate::stdlib;
use crate::value::ConstValue;
use std::fmt::Write as _;

/// the bytecode of one function.
#[derive(Debug, Clone, Default)]
pub struct Chunk {
    /// opcodes and their operands, see [`Opcode`].
    pub code: Vec<u8>,
    /// the source line each byte of `code` came from, counted from 1.
    pub source_lines: Vec<u32>,
    pub constants: Vec<ConstValue>,
    /// the function's variables. a variable's place here is its slot.
    pub locals: Vec<Local>,
}

/// a variable, and the stretch of code in which the program can name it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Local {
    /// empty for a value the program never named, like a loop's counter.
    pub name: String,
    pub from: usize,
    pub to: usize,
}

/// what the VM has to know about a struct to build one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructInfo {
    pub name: String,
    pub field_count: u16,
}

/// the variants every program has, by id.
pub const BUILTIN_VARIANTS: [(&str, &str); 4] = [
    ("Result", "Ok"),
    ("Result", "Err"),
    ("Option", "Some"),
    ("Option", "None"),
];
pub const OK: u16 = 0;
pub const ERR: u16 = 1;
pub const SOME: u16 = 2;
pub const NONE: u16 = 3;

/// everything the VM needs to run a program.
#[derive(Debug, Clone, Default)]
pub struct Program {
    /// a function's place here is the id it is called by.
    pub chunks: Vec<Chunk>,
    /// the names of `chunks`, like `main` or `Point.show`.
    pub fn_names: Vec<String>,
    pub main: Option<usize>,
    /// the enum and the name of every variant, by id.
    pub enum_variant_names: Vec<(String, String)>,
    pub structs: Vec<StructInfo>,
}

impl Chunk {
    pub fn new() -> Self {
        Self::default()
    }

    // ---- writing -----------------------------------------------------------

    pub fn write_op(&mut self, op: Opcode, line: u32) {
        self.write_u8(op as u8, line);
    }

    pub fn write_u8(&mut self, byte: u8, line: u32) {
        self.code.push(byte);
        self.source_lines.push(line);
    }

    pub fn write_u16(&mut self, operand: u16, line: u32) {
        for byte in operand.to_le_bytes() {
            self.write_u8(byte, line);
        }
    }

    pub fn write_i16(&mut self, operand: i16, line: u32) {
        self.write_u16(operand as u16, line);
    }

    /// the errors of this function and the next two have an empty span, because
    /// a chunk doesn't know which source it came from.
    pub fn add_constant(&mut self, value: ConstValue) -> Result<u16, QalaError> {
        let index = u16::try_from(self.constants.len()).map_err(|_| {
            too_big("this function has too many constants, and the limit is 65536".to_string())
        })?;
        self.constants.push(value);
        Ok(index)
    }

    /// write a jump that doesn't know where it goes yet. returns the place of
    /// its operand, for [`Chunk::patch_jump`].
    pub fn emit_jump(&mut self, op: Opcode, line: u32) -> usize {
        self.write_op(op, line);
        self.write_i16(0, line);
        self.code.len() - 2
    }

    /// make the jump whose operand is at `at` go to the end of the code so far.
    pub fn patch_jump(&mut self, at: usize) -> Result<(), QalaError> {
        let offset = jump_offset(at + 2, self.code.len())?;
        self.code[at..at + 2].copy_from_slice(&offset.to_le_bytes());
        Ok(())
    }

    /// jump back to `start`.
    pub fn emit_loop(&mut self, start: usize, line: u32) -> Result<(), QalaError> {
        let offset = jump_offset(self.code.len() + 3, start)?;
        self.write_op(Opcode::Jump, line);
        self.write_i16(offset, line);
        Ok(())
    }

    // ---- reading -----------------------------------------------------------

    pub fn read_u16(&self, at: usize) -> u16 {
        u16::from_le_bytes([self.code[at], self.code[at + 1]])
    }

    pub fn read_i16(&self, at: usize) -> i16 {
        self.read_u16(at) as i16
    }

    /// the program's own functions that this chunk can call. a method called
    /// through an interface could be that of any type, so all of them count.
    pub fn callees(&self, program: &Program) -> Vec<u16> {
        let mut ids = Vec::new();
        let mut at = 0;
        while at < self.code.len() {
            let op = Opcode::from_u8(self.code[at]);
            match op {
                Some(Opcode::Call) => ids.push(self.read_u16(at + 1)),
                Some(Opcode::Const | Opcode::CallMethod) => {
                    match self.constants.get(self.read_u16(at + 1) as usize) {
                        Some(ConstValue::Function(id)) => ids.push(*id),
                        Some(ConstValue::Str(name)) if op == Some(Opcode::CallMethod) => {
                            let method = format!(".{name}");
                            let named = program.fn_names.iter().enumerate();
                            let named = named.filter(|(_, name)| name.ends_with(&method));
                            ids.extend(named.map(|(id, _)| id as u16));
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
            at += 1 + op.map_or(0, |op| op.operand_bytes() as usize);
        }
        ids.retain(|id| *id < STDLIB_FN_BASE);
        ids
    }

    /// the code as a listing, one instruction a line: its offset, its name, its
    /// operand and its source line. the playground splits a line on spaces.
    pub fn disassemble(&self, program: &Program) -> String {
        let mut out = String::new();
        let mut at = 0;
        while at < self.code.len() {
            let line = self.source_lines[at];
            let Some(op) = Opcode::from_u8(self.code[at]) else {
                let _ = writeln!(out, "{at:>4}  <byte {}>  ; line {line}", self.code[at]);
                at += 1;
                continue;
            };
            let operand = self.operand_text(op, at, program);
            let _ = writeln!(
                out,
                "{at:>4}  {:<17} {operand:<20} ; line {line}",
                op.name()
            );
            at += 1 + op.operand_bytes() as usize;
        }
        out
    }

    /// the operand of the instruction at `at`, with names where the bytes only
    /// have numbers.
    fn operand_text(&self, op: Opcode, at: usize, program: &Program) -> String {
        let u16_at = |delta: usize| self.read_u16(at + delta) as usize;
        let count = |delta: usize| self.code[at + delta];
        let target = |delta: usize| {
            let after = (at + delta + 2) as isize;
            after + self.read_i16(at + delta) as isize
        };
        let variant = || match program.variant(self.read_u16(at + 1)) {
            Some((of, name)) => format!("{of}::{name}"),
            None => "?".to_string(),
        };
        match op {
            Opcode::Const => match self.constants.get(u16_at(1)) {
                Some(ConstValue::Function(id)) => program.fn_name(*id),
                // one line per instruction, so a newline has to stay escaped.
                Some(ConstValue::Str(text)) => format!("'{}'", text.escape_debug()),
                Some(value) => value.to_string(),
                None => "?".to_string(),
            },
            Opcode::GetLocal | Opcode::SetLocal => match self.locals.get(u16_at(1)) {
                Some(local) if !local.name.is_empty() => format!("{} {}", u16_at(1), local.name),
                _ => u16_at(1).to_string(),
            },
            Opcode::Jump | Opcode::JumpIfFalse | Opcode::JumpIfTrue => {
                format!("{:+} -> {}", self.read_i16(at + 1), target(1))
            }
            Opcode::Call => format!("{}/{}", program.fn_name(u16_at(1) as u16), count(3)),
            Opcode::CallValue => format!("/{}", count(1)),
            Opcode::CallMethod => match self.constants.get(u16_at(1)) {
                Some(ConstValue::Str(name)) => format!(".{name}/{}", count(3)),
                _ => "?".to_string(),
            },
            Opcode::MakeRange => if count(1) == 0 { ".." } else { "..=" }.to_string(),
            Opcode::MakeStruct => match program.structs.get(u16_at(1)) {
                Some(info) => info.name.clone(),
                None => "?".to_string(),
            },
            Opcode::MakeEnumVariant => format!("{}/{}", variant(), count(3)),
            Opcode::MatchVariant => format!("{} else -> {}", variant(), target(3)),
            Opcode::MakeArray | Opcode::MakeTuple | Opcode::Field | Opcode::ConcatN => {
                u16_at(1).to_string()
            }
            _ => String::new(),
        }
    }
}

/// how far a jump goes, counted from the instruction after it.
fn jump_offset(from: usize, to: usize) -> Result<i16, QalaError> {
    let offset = to as isize - from as isize;
    i16::try_from(offset).map_err(|_| {
        too_big(format!(
            "this function is too long: one jump is {} bytes, and the limit is 32767",
            offset.abs()
        ))
    })
}

fn too_big(message: String) -> QalaError {
    QalaError::Parse {
        span: Span::new(0, 0),
        message,
    }
}

impl Program {
    pub fn new() -> Self {
        let name = |(of, name): (&str, &str)| (of.to_string(), name.to_string());
        Program {
            enum_variant_names: BUILTIN_VARIANTS.map(name).to_vec(),
            ..Program::default()
        }
    }

    /// the enum a variant belongs to, and its own name.
    pub fn variant(&self, id: u16) -> Option<&(String, String)> {
        self.enum_variant_names.get(id as usize)
    }

    /// the name behind a function id: the program's own, or a built-in's.
    pub fn fn_name(&self, id: u16) -> String {
        match (self.fn_names.get(id as usize), stdlib::by_id(id)) {
            (Some(name), _) => name.clone(),
            (None, Some(builtin)) => builtin.name.to_string(),
            (None, None) => "?".to_string(),
        }
    }

    /// every chunk's listing under a line with its name.
    pub fn disassemble(&self) -> String {
        let mut out = String::new();
        for (id, chunk) in self.chunks.iter().enumerate() {
            let gap = if id == 0 { "" } else { "\n" };
            let name = self.fn_name(id as u16);
            let _ = writeln!(out, "{gap}== chunk: {name} (fn_id {id}) ==");
            out.push_str(&chunk.disassemble(self));
        }
        out
    }

    /// shorten the bytecode of every function, see [`crate::optimizer`].
    pub fn optimize(&mut self) {
        for chunk in &mut self.chunks {
            crate::optimizer::peephole(chunk);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_jump_lands_where_it_was_told_to() {
        let mut chunk = Chunk::new();
        let forward = chunk.emit_jump(Opcode::JumpIfFalse, 1);
        chunk.write_op(Opcode::Pop, 1);
        chunk.emit_loop(0, 1).expect("fits");
        chunk.patch_jump(forward).expect("fits");
        // the first counts from byte 3 to byte 7, the second from 7 to 0.
        assert_eq!(chunk.read_i16(forward), 4);
        assert_eq!(chunk.read_i16(5), -7);
    }

    #[test]
    fn what_the_operands_have_no_room_for_is_an_error() {
        let mut chunk = Chunk::new();
        let jump = chunk.emit_jump(Opcode::Jump, 1);
        for _ in 0..=i16::MAX {
            chunk.write_op(Opcode::Pop, 1);
        }
        assert!(chunk.patch_jump(jump).is_err());
        assert!(chunk.emit_loop(0, 1).is_err());
        for n in 0..=u16::MAX {
            assert_eq!(chunk.add_constant(ConstValue::Void).ok(), Some(n));
        }
        assert!(chunk.add_constant(ConstValue::Void).is_err());
    }

    #[test]
    fn a_listing_has_names_and_one_line_per_instruction() {
        let mut program = Program::new();
        program.fn_names = vec!["main".to_string(), "Circle.area".to_string()];
        program
            .enum_variant_names
            .push(("Shape".to_string(), "Circle".to_string()));
        program.structs.push(StructInfo {
            name: "Point".to_string(),
            field_count: 2,
        });
        let mut chunk = Chunk::new();
        chunk.locals.push(Local {
            name: "shape".to_string(),
            from: 0,
            to: 0,
        });
        chunk.constants = vec![
            ConstValue::Str("two\nlines".to_string()),
            ConstValue::Str("show".to_string()),
        ];
        for (op, operands) in [
            (Opcode::Const, &[0, 0][..]),
            (Opcode::GetLocal, &[0, 0]),
            (Opcode::JumpIfFalse, &[5, 0]),
            (Opcode::Call, &[1, 0, 1]),
            (Opcode::Call, &[0x41, 0x9c, 1]),
            (Opcode::CallValue, &[2]),
            (Opcode::CallMethod, &[1, 0, 1]),
            (Opcode::MakeRange, &[1]),
            (Opcode::MakeStruct, &[0, 0]),
            (Opcode::MakeEnumVariant, &[4, 0, 1]),
            (Opcode::MatchVariant, &[4, 0, 4, 0]),
            (Opcode::Return, &[]),
        ] {
            chunk.write_op(op, 1);
            for byte in operands {
                chunk.write_u8(*byte, 1);
            }
        }
        let listing: Vec<String> = chunk
            .disassemble(&program)
            .lines()
            .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect();
        assert_eq!(
            listing,
            [
                "0 CONST 'two\\nlines' ; line 1",
                "3 GET_LOCAL 0 shape ; line 1",
                "6 JUMP_IF_FALSE +5 -> 14 ; line 1",
                "9 CALL Circle.area/1 ; line 1",
                "13 CALL println/1 ; line 1",
                "17 CALL_VALUE /2 ; line 1",
                "19 CALL_METHOD .show/1 ; line 1",
                "23 MAKE_RANGE ..= ; line 1",
                "25 MAKE_STRUCT Point ; line 1",
                "28 MAKE_ENUM_VARIANT Shape::Circle/1 ; line 1",
                "32 MATCH_VARIANT Shape::Circle else -> 41 ; line 1",
                "37 RETURN ; line 1",
            ]
        );
    }
}
