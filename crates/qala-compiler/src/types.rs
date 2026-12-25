//! the types the checker gives to every expression.

use crate::ast::PrimType;
use crate::effects::Latent;

/// the name of a struct, enum or interface.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Symbol(pub String);

#[derive(Debug, Clone, PartialEq)]
pub enum QalaType {
    I64,
    F64,
    Bool,
    Str,
    Byte,
    /// what a function without a `-> T` returns.
    Void,
    /// `[T; n]` when there is a length, `[T]` when there isn't.
    Array(Box<QalaType>, Option<usize>),
    Tuple(Vec<QalaType>),
    Function {
        params: Vec<QalaType>,
        returns: Box<QalaType>,
        /// what calling it can do.
        effect: Latent,
    },
    /// a struct, enum or interface of the program.
    Named(Symbol),
    Result(Box<QalaType>, Box<QalaType>),
    Option(Box<QalaType>),
    /// what `open` returns.
    FileHandle,
    /// the type of a value that can't exist: what a bare `None` would hold, the
    /// error in `Ok(1)`, the value of a block that always returns. it fits
    /// anywhere.
    Never,
    /// stands in after an error, so one mistake doesn't report ten. a program
    /// that passes the checker has none left in it.
    Unknown,
}

impl QalaType {
    /// the one type two values can share, such as the arms of a `match`.
    pub fn join(&self, other: &QalaType) -> Option<QalaType> {
        use QalaType::*;
        let both = |a: &QalaType, b: &QalaType| a.join(b).map(Box::new);
        match (self, other) {
            (Unknown, _) | (_, Unknown) => Some(Unknown),
            (Never, t) | (t, Never) => Some(t.clone()),
            (Option(a), Option(b)) => Some(Option(both(a, b)?)),
            (Result(a, e), Result(b, f)) => Some(Result(both(a, b)?, both(e, f)?)),
            (Tuple(a), Tuple(b)) if a.len() == b.len() => {
                let elems = a.iter().zip(b).map(|(a, b)| a.join(b));
                Some(Tuple(elems.collect::<std::option::Option<_>>()?))
            }
            (
                Function {
                    params,
                    returns: a,
                    effect: e,
                },
                Function {
                    params: other,
                    returns: b,
                    effect: f,
                },
            ) if params == other => Some(Function {
                params: params.clone(),
                returns: both(a, b)?,
                effect: e.or(f),
            }),
            // arrays only when they are the same: both names for one array can
            // push to it.
            _ => (self == other).then(|| self.clone()),
        }
    }

    /// the way the type is written in a program. `_` is a part nobody has
    /// given a type yet, as in `Option<_>` for `None`.
    pub fn display(&self) -> String {
        use QalaType::*;
        let list = |types: &[QalaType]| {
            let types: Vec<String> = types.iter().map(QalaType::display).collect();
            types.join(", ")
        };
        match self {
            I64 => "i64".to_string(),
            F64 => "f64".to_string(),
            Bool => "bool".to_string(),
            Str => "str".to_string(),
            Byte => "byte".to_string(),
            Void => "void".to_string(),
            Array(elem, Some(n)) => format!("[{}; {n}]", elem.display()),
            Array(elem, None) => format!("[{}]", elem.display()),
            Tuple(elems) if elems.len() == 1 => format!("({},)", list(elems)),
            Tuple(elems) => format!("({})", list(elems)),
            Function {
                params,
                returns,
                effect,
            } => {
                // an `is` belongs to the outer function, so a function that is
                // returned needs brackets around its own.
                let returns = match returns.display() {
                    inner if inner.contains(" is ") && inner.starts_with("fn") => {
                        format!("({inner})")
                    }
                    other => other,
                };
                let is = match effect.known {
                    Some(known) if effect.of.is_empty() => format!(" is {known}"),
                    _ => String::new(),
                };
                format!("fn({}) -> {returns}{is}", list(params))
            }
            Named(Symbol(name)) => name.clone(),
            Result(ok, err) => format!("Result<{}, {}>", ok.display(), err.display()),
            Option(inner) => format!("Option<{}>", inner.display()),
            FileHandle => "FileHandle".to_string(),
            Never => "_".to_string(),
            Unknown => "?".to_string(),
        }
    }

    pub fn from_prim_type(p: &PrimType) -> Self {
        match p {
            PrimType::I64 => QalaType::I64,
            PrimType::F64 => QalaType::F64,
            PrimType::Bool => QalaType::Bool,
            PrimType::Str => QalaType::Str,
            PrimType::Byte => QalaType::Byte,
            PrimType::Void => QalaType::Void,
        }
    }
}

impl std::fmt::Display for QalaType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.display())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::{EffectSet, FnKey};

    fn function(returns: QalaType, effect: Latent) -> QalaType {
        QalaType::Function {
            params: vec![QalaType::I64],
            returns: Box::new(returns),
            effect,
        }
    }

    #[test]
    fn types_are_shown_the_way_they_are_written() {
        use QalaType::*;
        let pure = Latent::known(EffectSet::pure());
        for (ty, text) in [
            (Array(Box::new(I64), Some(5)), "[i64; 5]"),
            (Array(Box::new(Str), None), "[str]"),
            (Tuple(vec![I64]), "(i64,)"),
            (Tuple(vec![I64, Bool]), "(i64, bool)"),
            (Result(Box::new(F64), Box::new(Str)), "Result<f64, str>"),
            (Option(Box::new(Never)), "Option<_>"),
            (Named(Symbol("Shape".to_string())), "Shape"),
            (function(Bool, Latent::unsaid()), "fn(i64) -> bool"),
            (function(Bool, pure.clone()), "fn(i64) -> bool is pure"),
            (
                function(function(Byte, pure), Latent::known(EffectSet::io())),
                "fn(i64) -> (fn(i64) -> byte is pure) is io",
            ),
        ] {
            assert_eq!(ty.display(), text);
        }
    }

    #[test]
    fn a_value_that_could_be_two_functions_keeps_both() {
        let named = |name: &str| {
            let key = FnKey {
                type_name: None,
                name: name.to_string(),
            };
            function(QalaType::I64, Latent::function(key))
        };
        let joined = named("double").join(&named("shout")).expect("one type");
        let QalaType::Function { effect, .. } = joined else {
            panic!("still a function");
        };
        assert_eq!(effect.of.len(), 2);
    }

    #[test]
    fn arrays_only_share_a_type_when_it_is_the_same() {
        let array = |elem| QalaType::Array(Box::new(QalaType::Option(Box::new(elem))), None);
        assert_eq!(array(QalaType::Never).join(&array(QalaType::I64)), None);
        assert!(array(QalaType::I64).join(&array(QalaType::I64)).is_some());
    }
}
