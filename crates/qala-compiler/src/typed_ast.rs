//! the tree the checker hands to the code generators. it has the shape of
//! `ast.rs`, with a type on every expression and every name already looked up:
//! a local, a function and a variant are three different nodes, so nobody after
//! the checker has to guess what a name means.
//!
//! a pipeline is gone by now. `x |> f(a)` is the call `f(x, a)`.

use crate::ast::{BinOp, Pattern, UnaryOp};
use crate::effects::{EffectSet, FnKey};
use crate::span::Span;
use crate::types::QalaType;

pub type TypedAst = Vec<TypedItem>;

#[derive(Debug, Clone, PartialEq)]
pub enum TypedItem {
    Fn(TypedFnDecl),
    Struct(TypedStructDecl),
    Enum(TypedEnumDecl),
    Interface(TypedInterfaceDecl),
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypedFnDecl {
    /// `Some("Point")` for `fn Point.show(self)`.
    pub type_name: Option<String>,
    pub name: String,
    pub params: Vec<TypedParam>,
    pub ret_ty: QalaType,
    /// what the function does, worked out from its calls.
    pub effect: EffectSet,
    pub body: TypedBlock,
    pub span: Span,
}

impl TypedFnDecl {
    pub fn key(&self) -> FnKey {
        FnKey {
            type_name: self.type_name.clone(),
            name: self.name.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypedParam {
    pub is_self: bool,
    pub name: String,
    pub ty: QalaType,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypedStructDecl {
    pub name: String,
    pub fields: Vec<TypedField>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypedField {
    pub name: String,
    pub ty: QalaType,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypedEnumDecl {
    pub name: String,
    pub variants: Vec<TypedVariant>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypedVariant {
    pub name: String,
    pub fields: Vec<QalaType>,
}

/// nothing is left to do for an interface after checking. the methods are found
/// by the value's own type when the program runs.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedInterfaceDecl {
    pub name: String,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypedBlock {
    pub stmts: Vec<TypedStmt>,
    /// the last expression, when nothing follows it.
    pub value: Option<Box<TypedExpr>>,
    /// the value's type, `Void` without one, or `Never` when the block always
    /// leaves first.
    pub ty: QalaType,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypedStmt {
    Let {
        name: String,
        ty: QalaType,
        init: TypedExpr,
        span: Span,
    },
    If {
        cond: TypedExpr,
        then_block: TypedBlock,
        else_branch: Option<TypedElseBranch>,
        span: Span,
    },
    While {
        cond: TypedExpr,
        body: TypedBlock,
        span: Span,
    },
    For {
        var: String,
        var_ty: QalaType,
        iter: TypedExpr,
        body: TypedBlock,
        span: Span,
    },
    Return {
        value: Option<TypedExpr>,
        span: Span,
    },
    Break {
        span: Span,
    },
    Continue {
        span: Span,
    },
    Defer {
        expr: TypedExpr,
        span: Span,
    },
    Expr {
        expr: TypedExpr,
        span: Span,
    },
}

impl TypedStmt {
    pub fn span(&self) -> Span {
        match self {
            TypedStmt::Let { span, .. }
            | TypedStmt::If { span, .. }
            | TypedStmt::While { span, .. }
            | TypedStmt::For { span, .. }
            | TypedStmt::Return { span, .. }
            | TypedStmt::Break { span }
            | TypedStmt::Continue { span }
            | TypedStmt::Defer { span, .. }
            | TypedStmt::Expr { span, .. } => *span,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypedElseBranch {
    Block(TypedBlock),
    If(Box<TypedStmt>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypedExpr {
    Int {
        value: i64,
        ty: QalaType,
        span: Span,
    },
    Float {
        value: f64,
        ty: QalaType,
        span: Span,
    },
    Byte {
        value: u8,
        ty: QalaType,
        span: Span,
    },
    Str {
        value: String,
        ty: QalaType,
        span: Span,
    },
    Bool {
        value: bool,
        ty: QalaType,
        span: Span,
    },
    /// a local: a `let`, a parameter, a loop variable or a name in a pattern.
    Local {
        name: String,
        ty: QalaType,
        span: Span,
    },
    /// a function of the program or a built-in, by name.
    Function {
        key: FnKey,
        ty: QalaType,
        span: Span,
    },
    /// `Red`, `Circle(2.0)`, `Some(x)`.
    Variant {
        of: String,
        name: String,
        args: Vec<TypedExpr>,
        ty: QalaType,
        span: Span,
    },
    Paren {
        inner: Box<TypedExpr>,
        ty: QalaType,
        span: Span,
    },
    Tuple {
        elems: Vec<TypedExpr>,
        ty: QalaType,
        span: Span,
    },
    ArrayLit {
        elems: Vec<TypedExpr>,
        ty: QalaType,
        span: Span,
    },
    ArrayRepeat {
        value: Box<TypedExpr>,
        count: Box<TypedExpr>,
        ty: QalaType,
        span: Span,
    },
    /// the fields are in the order the literal gives them.
    StructLit {
        name: String,
        fields: Vec<TypedFieldInit>,
        ty: QalaType,
        span: Span,
    },
    FieldAccess {
        obj: Box<TypedExpr>,
        name: String,
        ty: QalaType,
        span: Span,
    },
    /// a call through an interface: which method runs depends on the value. any
    /// other method call is a plain [`TypedExpr::Call`] with the receiver in
    /// front.
    MethodCall {
        receiver: Box<TypedExpr>,
        name: String,
        args: Vec<TypedExpr>,
        ty: QalaType,
        span: Span,
    },
    /// a call. the callee is a [`TypedExpr::Function`], or any other expression
    /// that has a function for a value.
    Call {
        callee: Box<TypedExpr>,
        args: Vec<TypedExpr>,
        ty: QalaType,
        span: Span,
    },
    Index {
        obj: Box<TypedExpr>,
        index: Box<TypedExpr>,
        ty: QalaType,
        span: Span,
    },
    Try {
        expr: Box<TypedExpr>,
        ty: QalaType,
        span: Span,
    },
    Unary {
        op: UnaryOp,
        operand: Box<TypedExpr>,
        ty: QalaType,
        span: Span,
    },
    Binary {
        op: BinOp,
        lhs: Box<TypedExpr>,
        rhs: Box<TypedExpr>,
        ty: QalaType,
        span: Span,
    },
    Range {
        start: Box<TypedExpr>,
        end: Box<TypedExpr>,
        inclusive: bool,
        ty: QalaType,
        span: Span,
    },
    Comptime {
        body: Box<TypedExpr>,
        ty: QalaType,
        span: Span,
    },
    Block {
        block: TypedBlock,
        ty: QalaType,
        span: Span,
    },
    Match {
        scrutinee: Box<TypedExpr>,
        arms: Vec<TypedMatchArm>,
        ty: QalaType,
        span: Span,
    },
    OrElse {
        expr: Box<TypedExpr>,
        fallback: Box<TypedExpr>,
        ty: QalaType,
        span: Span,
    },
    Interpolation {
        parts: Vec<TypedInterpPart>,
        ty: QalaType,
        span: Span,
    },
}

/// every variant has a `ty` and a `span`; this picks one of them.
macro_rules! of_any_expr {
    ($expr:expr, $field:ident) => {
        match $expr {
            TypedExpr::Int { $field, .. }
            | TypedExpr::Float { $field, .. }
            | TypedExpr::Byte { $field, .. }
            | TypedExpr::Str { $field, .. }
            | TypedExpr::Bool { $field, .. }
            | TypedExpr::Local { $field, .. }
            | TypedExpr::Function { $field, .. }
            | TypedExpr::Variant { $field, .. }
            | TypedExpr::Paren { $field, .. }
            | TypedExpr::Tuple { $field, .. }
            | TypedExpr::ArrayLit { $field, .. }
            | TypedExpr::ArrayRepeat { $field, .. }
            | TypedExpr::StructLit { $field, .. }
            | TypedExpr::FieldAccess { $field, .. }
            | TypedExpr::MethodCall { $field, .. }
            | TypedExpr::Call { $field, .. }
            | TypedExpr::Index { $field, .. }
            | TypedExpr::Try { $field, .. }
            | TypedExpr::Unary { $field, .. }
            | TypedExpr::Binary { $field, .. }
            | TypedExpr::Range { $field, .. }
            | TypedExpr::Comptime { $field, .. }
            | TypedExpr::Block { $field, .. }
            | TypedExpr::Match { $field, .. }
            | TypedExpr::OrElse { $field, .. }
            | TypedExpr::Interpolation { $field, .. } => $field,
        }
    };
}

impl TypedExpr {
    pub fn ty(&self) -> &QalaType {
        of_any_expr!(self, ty)
    }

    pub fn span(&self) -> Span {
        *of_any_expr!(self, span)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypedFieldInit {
    pub name: String,
    pub value: TypedExpr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypedInterpPart {
    Literal(String),
    Expr(TypedExpr),
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypedMatchArm {
    /// a bare `Red` is a variant here if the enum has one, and a name otherwise.
    pub pattern: Pattern,
    pub guard: Option<TypedExpr>,
    pub body: TypedMatchArmBody,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypedMatchArmBody {
    Expr(Box<TypedExpr>),
    Block(TypedBlock),
}
