//! the instructions of the VM.
//!
//! an instruction is one byte for the opcode and up to four for its operands,
//! which are little-endian. bytecode is never written to disk, so the numbers
//! can change from one version to the next.

/// ids from here up are functions written in Rust, see [`crate::stdlib`]. below
/// it they are places in `Program::chunks`.
pub const STDLIB_FN_BASE: u16 = 40_000;

/// one line per opcode: its name here, its name in a listing, and how many
/// bytes of operands follow it.
macro_rules! opcodes {
    ($($(#[$doc:meta])* $op:ident $name:literal $operands:literal)*) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(u8)]
        pub enum Opcode {
            $($(#[$doc])* $op,)*
        }

        impl Opcode {
            /// the opcode a byte stands for, if it stands for one.
            pub fn from_u8(byte: u8) -> Option<Opcode> {
                const ALL: &[Opcode] = &[$(Opcode::$op),*];
                ALL.get(byte as usize).copied()
            }

            /// the name a listing prints.
            pub fn name(self) -> &'static str {
                match self {
                    $(Opcode::$op => $name,)*
                }
            }

            /// how many bytes of operands come after the opcode.
            pub fn operand_bytes(self) -> u8 {
                match self {
                    $(Opcode::$op => $operands,)*
                }
            }
        }
    };
}

opcodes! {
    /// push the constant with this index (`u16`).
    Const "CONST" 2
    Pop "POP" 0
    Dup "DUP" 0

    /// push the variable in this slot (`u16`).
    GetLocal "GET_LOCAL" 2
    /// pop a value into this slot (`u16`).
    SetLocal "SET_LOCAL" 2

    // whole numbers. these stop the program on overflow and on a zero divisor.
    Add "ADD" 0
    Sub "SUB" 0
    Mul "MUL" 0
    Div "DIV" 0
    Mod "MOD" 0
    Neg "NEG" 0

    // floats. these never stop the program.
    FAdd "F_ADD" 0
    FSub "F_SUB" 0
    FMul "F_MUL" 0
    FDiv "F_DIV" 0
    FMod "F_MOD" 0
    FNeg "F_NEG" 0

    /// compare two values of the same type, whatever that is.
    Eq "EQ" 0
    Ne "NE" 0
    /// order two numbers, strings, bytes or bools.
    Lt "LT" 0
    Le "LE" 0
    Gt "GT" 0
    Ge "GE" 0

    // floats have their own, because nothing equals `NaN`.
    FEq "F_EQ" 0
    FNe "F_NE" 0
    FLt "F_LT" 0
    FLe "F_LE" 0
    FGt "F_GT" 0
    FGe "F_GE" 0

    Not "NOT" 0

    /// add an `i16` to the position after this instruction. every jump works
    /// this way.
    Jump "JUMP" 2
    /// pop a bool and jump if it is false.
    JumpIfFalse "JUMP_IF_FALSE" 2
    /// pop a bool and jump if it is true.
    JumpIfTrue "JUMP_IF_TRUE" 2

    /// call the function with this id (`u16`) with this many arguments (`u8`).
    /// they are on the stack, the last one on top, and the result replaces them.
    Call "CALL" 3
    /// call the function value below this many arguments (`u8`).
    CallValue "CALL_VALUE" 1
    /// call a method by its name, a constant (`u16`), on a value whose type is
    /// only known now. the count (`u8`) includes that value.
    CallMethod "CALL_METHOD" 3
    /// leave the function with the value on top.
    Return "RETURN" 0

    /// pop this many values (`u16`) into an array.
    MakeArray "MAKE_ARRAY" 2
    /// pop an end and a start and push the array of numbers between them. the
    /// `u8` says whether the end is part of it.
    MakeRange "MAKE_RANGE" 1
    MakeTuple "MAKE_TUPLE" 2
    /// pop the fields of the struct with this id (`u16`), in the order the
    /// struct declares them.
    MakeStruct "MAKE_STRUCT" 2
    /// build the variant with this id (`u16`) out of this many values (`u8`).
    MakeEnumVariant "MAKE_ENUM_VARIANT" 3
    /// pop an index and an array and push the element.
    Index "INDEX" 0
    /// pop a struct or a tuple and push its value number `u16`.
    Field "FIELD" 2
    /// pop an array or a string and push its length.
    Len "LEN" 0

    /// turn the value on top into a string.
    ToStr "TO_STR" 0
    /// join this many values (`u16`) into one string.
    ConcatN "CONCAT_N" 2

    /// is the value on top this variant (`u16`)? if so, what it holds takes its
    /// place. if not, it stays and the `i16` jump is taken.
    MatchVariant "MATCH_VARIANT" 4

    /// stop. the compiler never writes this one, since the last `RETURN` ends a
    /// program.
    Halt "HALT" 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_byte_is_the_opcode_it_was_written_as_or_nothing() {
        for byte in 0..=u8::MAX {
            match Opcode::from_u8(byte) {
                Some(op) => assert_eq!(op as u8, byte, "{}", op.name()),
                None => assert!(byte > Opcode::Halt as u8, "{byte} has no opcode"),
            }
        }
    }
}
