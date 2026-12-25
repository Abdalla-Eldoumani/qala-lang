//! expressions. each one leaves its value in `x0`, and can use `x9` and `x10`
//! on the way.

use super::{Backend, Stop, symbol, unsupported};
use crate::ast::{BinOp, UnaryOp};
use crate::errors::QalaError;
use crate::span::Span;
use crate::typed_ast::TypedExpr;

impl Backend {
    pub(super) fn expr(&mut self, expr: &TypedExpr) -> Result<(), QalaError> {
        match expr {
            TypedExpr::Int { value, .. } => self.load(*value),
            TypedExpr::Bool { value, .. } => self.load(i64::from(*value)),
            TypedExpr::Local { name, span, .. } => {
                let slot = self.slot_of(name);
                let slot = slot.ok_or_else(|| unsupported(*span, &format!("`{name}` here")))?;
                self.insn(&format!("ldr     x0, [x29, {slot}]"), name);
            }
            TypedExpr::Paren { inner, .. } => self.expr(inner)?,
            TypedExpr::Block { block, .. } => self.block(block)?,
            TypedExpr::Call {
                callee, args, span, ..
            } => self.call(callee, args, *span)?,
            TypedExpr::Unary { op, operand, .. } => self.unary(op, operand)?,
            TypedExpr::Binary { op, lhs, rhs, .. } => match op {
                BinOp::And => self.short_circuit(lhs, rhs, false)?,
                BinOp::Or => self.short_circuit(lhs, rhs, true)?,
                _ => self.binary(op, lhs, rhs)?,
            },
            _ => return Err(unsupported(expr.span(), name_of(expr))),
        }
        Ok(())
    }

    fn load(&mut self, value: i64) {
        // `mov` has room for 16 bits. the assembler puts anything longer next
        // to the code and loads it from there.
        if (-65536..=65535).contains(&value) {
            self.insn(&format!("mov     x0, {value}"), "");
        } else {
            self.insn(&format!("ldr     x0, ={value}"), "");
        }
    }

    fn unary(&mut self, op: &UnaryOp, operand: &TypedExpr) -> Result<(), QalaError> {
        if let (UnaryOp::Neg, TypedExpr::Int { value, .. }) = (op, operand) {
            self.load(-value);
            return Ok(());
        }
        self.expr(operand)?;
        match op {
            UnaryOp::Not => self.insn("eor     x0, x0, 1", ""),
            UnaryOp::Neg => {
                self.insn("negs    x0, x0", "");
                self.stop_if("vs", Stop::Overflow);
            }
        }
        Ok(())
    }

    /// put the left side in `x9` and the right one in `x0`, then do `op`.
    fn binary(&mut self, op: &BinOp, lhs: &TypedExpr, rhs: &TypedExpr) -> Result<(), QalaError> {
        self.expr(lhs)?;
        let left = self.claim();
        self.insn(&format!("str     x0, [x29, {left}]"), "left side");
        self.expr(rhs)?;
        self.insn(&format!("ldr     x9, [x29, {left}]"), "left side");
        self.release(1);
        match op {
            BinOp::Add => {
                self.insn("adds    x0, x9, x0", "");
                self.stop_if("vs", Stop::Overflow);
            }
            BinOp::Sub => {
                self.insn("subs    x0, x9, x0", "");
                self.stop_if("vs", Stop::Overflow);
            }
            BinOp::Mul => {
                // the upper half of the product is all sign, or it didn't fit.
                self.insn("smulh   x10, x9, x0", "");
                self.insn("mul     x0, x9, x0", "");
                self.insn("cmp     x10, x0, asr 63", "");
                self.stop_if("ne", Stop::Overflow);
            }
            BinOp::Div => {
                self.check_divisor(rhs, Stop::DivisionByZero);
                self.insn("sdiv    x0, x9, x0", "");
            }
            BinOp::Rem => {
                self.check_divisor(rhs, Stop::ModuloByZero);
                self.insn("sdiv    x10, x9, x0", "");
                self.insn("msub    x0, x10, x0, x9", "left - quotient * right");
            }
            BinOp::Eq => self.compare("eq"),
            BinOp::Ne => self.compare("ne"),
            BinOp::Lt => self.compare("lt"),
            BinOp::Le => self.compare("le"),
            BinOp::Gt => self.compare("gt"),
            BinOp::Ge | BinOp::And | BinOp::Or => self.compare("ge"),
        }
        Ok(())
    }

    fn compare(&mut self, condition: &str) {
        self.insn("cmp     x9, x0", "");
        self.insn(&format!("cset    x0, {condition}"), "");
    }

    fn stop_if(&mut self, condition: &str, why: Stop) {
        let label = self.stop(why);
        self.insn(&format!("b.{condition}    {label}"), "");
    }

    /// `sdiv` answers 0 for a zero divisor, and the smallest number for the
    /// smallest number divided by -1. neither is an answer.
    fn check_divisor(&mut self, divisor: &TypedExpr, zero: Stop) {
        if let TypedExpr::Int { value: 1.., .. } = divisor {
            return;
        }
        let label = self.stop(zero);
        self.insn(&format!("cbz     x0, {label}"), "");
        // if the divisor is -1, take 1 from the left side. that only overflows
        // when it is the smallest number.
        self.insn("cmn     x0, 1", "");
        self.insn("ccmp    x9, 1, 0, eq", "");
        self.stop_if("vs", Stop::Overflow);
    }

    /// `&&` and `||`. the right side only runs when the left one doesn't settle
    /// it, and otherwise the left one's value is the answer.
    fn short_circuit(
        &mut self,
        lhs: &TypedExpr,
        rhs: &TypedExpr,
        settles: bool,
    ) -> Result<(), QalaError> {
        let end = self.new_label(if settles { "or" } else { "and" });
        self.expr(lhs)?;
        let branch = if settles { "cbnz" } else { "cbz " };
        self.insn(&format!("{branch}    x0, {end}"), "");
        self.expr(rhs)?;
        self.label(&end);
        Ok(())
    }

    fn call(
        &mut self,
        callee: &TypedExpr,
        args: &[TypedExpr],
        span: Span,
    ) -> Result<(), QalaError> {
        let TypedExpr::Function { key, .. } = callee else {
            return Err(unsupported(callee.span(), "functions as values"));
        };
        let name = &key.name;
        if key.type_name.is_some() {
            return Err(unsupported(span, "methods"));
        }
        if crate::stdlib::find(name).is_some() {
            return match (name.as_str(), args) {
                ("print", [text]) => self.print(text, false),
                ("println", [text]) => self.print(text, true),
                _ => Err(unsupported(span, &format!("`{name}`"))),
            };
        }
        if name == "main" {
            // it always leaves 0, the exit code.
            return Err(unsupported(span, "calling `main`"));
        }
        let slots = self.wait(args)?;
        for (n, slot) in slots.iter().enumerate() {
            self.insn(&format!("ldr     x{n}, [x29, {slot}]"), "");
        }
        self.insn(&format!("bl      {}", symbol(name)), "");
        self.release(slots.len());
        Ok(())
    }

    /// work out several values and leave each in a slot. an argument can be a
    /// call itself, and would overwrite the ones that are already in registers.
    pub(super) fn wait<'e>(
        &mut self,
        values: impl IntoIterator<Item = &'e TypedExpr>,
    ) -> Result<Vec<usize>, QalaError> {
        let mut slots = Vec::new();
        for (n, value) in values.into_iter().enumerate() {
            self.expr(value)?;
            let slot = self.claim();
            self.insn(&format!("str     x0, [x29, {slot}]"), &format!("arg {n}"));
            slots.push(slot);
        }
        Ok(slots)
    }
}

/// what a program would call this kind of expression.
fn name_of(expr: &TypedExpr) -> &'static str {
    match expr {
        TypedExpr::Float { .. } => "floats",
        TypedExpr::Byte { .. } => "bytes",
        TypedExpr::Str { .. } | TypedExpr::Interpolation { .. } => "strings",
        TypedExpr::Function { .. } => "functions as values",
        TypedExpr::Variant { .. } => "enums",
        TypedExpr::Tuple { .. } => "tuples",
        TypedExpr::ArrayLit { .. } | TypedExpr::ArrayRepeat { .. } | TypedExpr::Index { .. } => {
            "arrays"
        }
        TypedExpr::StructLit { .. } | TypedExpr::FieldAccess { .. } => "structs",
        TypedExpr::MethodCall { .. } => "methods",
        TypedExpr::Try { .. } => "`?`",
        TypedExpr::Range { .. } => "a range outside a `for`",
        TypedExpr::Comptime { .. } => "`comptime`",
        TypedExpr::Match { .. } => "`match`",
        TypedExpr::OrElse { .. } => "`or`",
        _ => "this",
    }
}
