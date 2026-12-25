//! `print` and `println` become `printf`. there are no strings here at run time,
//! so the text has to be written out in the call, with integers and bools in it.

use super::{Backend, unsupported};
use crate::ast::BinOp;
use crate::errors::QalaError;
use crate::typed_ast::{TypedExpr, TypedInterpPart};
use crate::types::QalaType;

/// `x0` holds the format, which leaves `x1` to `x7`.
const VALUES_PER_CALL: usize = 7;

enum Piece<'a> {
    Text(&'a str),
    Value(&'a TypedExpr),
}

impl Backend {
    pub(super) fn print(&mut self, text: &TypedExpr, newline: bool) -> Result<(), QalaError> {
        let mut pieces = Vec::new();
        take_apart(text, &mut pieces)?;
        if newline {
            pieces.push(Piece::Text("\n"));
        }
        // C ends a string at the first of these.
        let has_zero = |piece: &Piece| matches!(piece, Piece::Text(text) if text.contains('\0'));
        if pieces.iter().any(has_zero) {
            return Err(unsupported(text.span(), "a zero byte in a string"));
        }
        let values = pieces.iter().filter_map(|piece| match piece {
            Piece::Value(value) => Some(*value),
            Piece::Text(_) => None,
        });
        // every value first. working one out can print something too, and that
        // comes before this line.
        let slots = self.wait(values)?;
        let mut waiting = slots.iter();
        let mut format = String::new();
        let mut now = Vec::new();
        for piece in &pieces {
            match piece {
                Piece::Text(text) => format.push_str(&text.replace('%', "%%")),
                Piece::Value(value) => {
                    if now.len() == VALUES_PER_CALL {
                        self.printf(&format, &now);
                        format.clear();
                        now.clear();
                    }
                    let is_bool = *value.ty() == QalaType::Bool;
                    format.push_str(if is_bool { "%s" } else { "%lld" });
                    now.extend(waiting.next().map(|slot| (*slot, is_bool)));
                }
            }
        }
        if !format.is_empty() {
            self.printf(&format, &now);
        }
        self.release(slots.len());
        Ok(())
    }

    /// print `format` with the values in these slots. a bool is shown as a word.
    fn printf(&mut self, format: &str, values: &[(usize, bool)]) {
        for (n, (slot, is_bool)) in (1..).zip(values) {
            self.insn(&format!("ldr     x{n}, [x29, {slot}]"), "");
            if *is_bool {
                let yes = self.string("true");
                let no = self.string("false");
                self.insn(&format!("ldr     x9, ={yes}"), "");
                self.insn(&format!("ldr     x10, ={no}"), "");
                self.insn(&format!("cmp     x{n}, 0"), "");
                self.insn(&format!("csel    x{n}, x9, x10, ne"), "");
            }
        }
        let format = self.string(format);
        self.insn(&format!("ldr     x0, ={format}"), "");
        self.insn("bl      printf", "");
    }
}

fn take_apart<'a>(text: &'a TypedExpr, pieces: &mut Vec<Piece<'a>>) -> Result<(), QalaError> {
    match text {
        TypedExpr::Str { value, .. } => pieces.push(Piece::Text(value)),
        TypedExpr::Paren { inner, .. } => take_apart(inner, pieces)?,
        TypedExpr::Binary {
            op: BinOp::Add,
            lhs,
            rhs,
            ..
        } => {
            take_apart(lhs, pieces)?;
            take_apart(rhs, pieces)?;
        }
        TypedExpr::Interpolation { parts, .. } => {
            for part in parts {
                match part {
                    TypedInterpPart::Literal(text) => pieces.push(Piece::Text(text)),
                    TypedInterpPart::Expr(value) => match value.ty() {
                        QalaType::I64 | QalaType::Bool => pieces.push(Piece::Value(value)),
                        QalaType::Str => take_apart(value, pieces)?,
                        ty => {
                            let what = format!("{} values in a string", ty.display());
                            return Err(unsupported(value.span(), &what));
                        }
                    },
                }
            }
        }
        _ => {
            let what = "strings that aren't written out in the `print`";
            return Err(unsupported(text.span(), what));
        }
    }
    Ok(())
}
