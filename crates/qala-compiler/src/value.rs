//! values, twice: [`ConstValue`] is one the compiler knows, and [`Value`] is
//! the eight bytes the VM works with while a program runs.
//!
//! a float needs all eight. everything else hides in the floats that aren't
//! numbers. with its eleven exponent bits and the one after them set, a double
//! is a `NaN` whatever the other bits say. three of those say what kind of
//! value it is, and that leaves 48 for the value.
//!
//! ```text
//! 0 11111111111 1 010 ................................................
//!   \___ NaN ____/ kind \____________ 48 bits of value ______________/
//! ```
//!
//! an integer that doesn't fit in 48 bits lives on the heap, and so does
//! anything bigger than a number: strings, arrays, structs.

/// a value the compiler already knows, kept in a chunk's constants.
#[derive(Debug, Clone, PartialEq)]
pub enum ConstValue {
    I64(i64),
    F64(f64),
    Bool(bool),
    Byte(u8),
    Str(String),
    Void,
    /// the id of a function, see [`crate::chunk::Program`].
    Function(u16),
}

impl std::fmt::Display for ConstValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConstValue::I64(n) => write!(f, "{n}"),
            ConstValue::F64(x) => write!(f, "{x}"),
            ConstValue::Bool(b) => write!(f, "{b}"),
            ConstValue::Byte(b) => write!(f, "b'\\x{b:02x}'"),
            ConstValue::Str(s) => write!(f, "'{s}'"),
            ConstValue::Void => f.write_str("()"),
            ConstValue::Function(id) => write!(f, "fn#{id}"),
        }
    }
}

const KIND: u64 = 0xFFFF << 48;
const NAN: u64 = 0x7FF8 << 48;
const INT: u64 = 0x7FFA << 48;
const FUNCTION: u64 = 0x7FFB << 48;
const BOOL: u64 = 0x7FFC << 48;
const BYTE: u64 = 0x7FFD << 48;
const VOID: u64 = 0x7FFE << 48;
const POINTER: u64 = 0x7FFF << 48;

/// a value while the program runs. copying one that lives on the heap copies
/// the pointer, so two names can mean the same array.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Value(u64);

impl Value {
    pub fn f64(x: f64) -> Value {
        // some way of making a `NaN` could set the bits a kind is made of.
        Value(if x.is_nan() { NAN } else { x.to_bits() })
    }

    /// `None` when `n` needs more than 48 bits.
    pub fn small_int(n: i64) -> Option<Value> {
        let value = Value(INT | (n as u64 & !KIND));
        (value.as_small_int() == Some(n)).then_some(value)
    }

    pub fn bool(b: bool) -> Value {
        Value(BOOL | u64::from(b))
    }

    pub fn byte(b: u8) -> Value {
        Value(BYTE | u64::from(b))
    }

    pub fn void() -> Value {
        Value(VOID)
    }

    /// what a variable's slot holds before the variable is set. a program can't
    /// get at it.
    pub fn unset() -> Value {
        Value(VOID | 1)
    }

    pub fn function(id: u16) -> Value {
        Value(FUNCTION | u64::from(id))
    }

    /// a place on the VM's heap.
    pub fn pointer(slot: u32) -> Value {
        Value(POINTER | u64::from(slot))
    }

    fn data(self, kind: u64) -> Option<u64> {
        (self.0 & KIND == kind).then_some(self.0 & !KIND)
    }

    pub fn as_f64(self) -> Option<f64> {
        let boxed = (INT..=POINTER).contains(&(self.0 & KIND));
        (!boxed).then_some(f64::from_bits(self.0))
    }

    pub fn as_small_int(self) -> Option<i64> {
        // shifting up and back down again copies the sign into the top bits.
        self.data(INT).map(|bits| (bits << 16) as i64 >> 16)
    }

    pub fn as_bool(self) -> Option<bool> {
        self.data(BOOL).map(|bits| bits != 0)
    }

    pub fn as_byte(self) -> Option<u8> {
        self.data(BYTE).map(|bits| bits as u8)
    }

    pub fn is_void(self) -> bool {
        self == Value::void()
    }

    pub fn is_unset(self) -> bool {
        self == Value::unset()
    }

    pub fn as_function(self) -> Option<u16> {
        self.data(FUNCTION).map(|bits| bits as u16)
    }

    pub fn as_pointer(self) -> Option<u32> {
        self.data(POINTER).map(|bits| bits as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// every way to read `value`. exactly one of them may answer.
    fn readings(value: Value) -> [bool; 7] {
        [
            value.as_f64().is_some(),
            value.as_small_int().is_some(),
            value.as_bool().is_some(),
            value.as_byte().is_some(),
            value.is_void(),
            value.as_function().is_some(),
            value.as_pointer().is_some(),
        ]
    }

    #[test]
    fn a_value_is_one_kind_of_thing() {
        assert_eq!(size_of::<Value>(), 8);
        for (kind, value) in [
            Value::f64(-0.5),
            Value::small_int(-1).expect("small"),
            Value::bool(true),
            Value::byte(255),
            Value::void(),
            Value::function(u16::MAX),
            Value::pointer(u32::MAX),
        ]
        .into_iter()
        .enumerate()
        {
            let expected: [bool; 7] = std::array::from_fn(|n| n == kind);
            assert_eq!(readings(value), expected, "{kind}");
        }
    }

    #[test]
    fn every_float_comes_back_as_it_went_in() {
        for x in [
            0.0,
            -0.0,
            1.5,
            f64::MIN,
            f64::MAX,
            f64::MIN_POSITIVE,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let back = Value::f64(x).as_f64().expect("a float");
            assert_eq!(back.to_bits(), x.to_bits(), "{x}");
        }
        // a `NaN` can carry any bits, and some of them spell a pointer.
        for bits in [NAN, INT | 3, BOOL | 1, POINTER | 7, u64::MAX] {
            let back = Value::f64(f64::from_bits(bits)).as_f64();
            assert!(back.is_some_and(f64::is_nan), "{bits:x}");
        }
    }

    #[test]
    fn an_integer_fits_if_it_needs_48_bits_or_less() {
        let most = (1i64 << 47) - 1;
        for n in [0, 1, -1, 42, most, -most - 1] {
            assert_eq!(Value::small_int(n).and_then(Value::as_small_int), Some(n));
        }
        for n in [most + 1, -most - 2, i64::MAX, i64::MIN] {
            assert!(Value::small_int(n).is_none(), "{n}");
        }
    }
}
