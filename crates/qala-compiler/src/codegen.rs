//! turns the checked tree into bytecode, one chunk per function.
//!
//! an expression always leaves exactly one value on the stack and a statement
//! leaves none, so whatever is around them can count on it. names are slots:
//! every binding gets one of its own.
//!
//! `comptime` runs on the same VM the program will, right here, while the rest
//! is still being compiled. see [`Codegen::run_now`].

use crate::ast::{BinOp, Pattern, UnaryOp};
use crate::chunk::{BUILTIN_VARIANTS, Chunk, Local, OK, Program, SOME, StructInfo};
use crate::effects::FnKey;
use crate::errors::QalaError;
use crate::opcode::{Opcode, STDLIB_FN_BASE};
use crate::span::{LineIndex, Span};
use crate::stdlib;
use crate::typed_ast::*;
use crate::types::{QalaType, Symbol};
use crate::value::ConstValue;
use crate::vm::Vm;
use std::collections::{HashMap, HashSet};

/// how many instructions one `comptime` may run.
const COMPTIME_BUDGET: u64 = 100_000;

pub fn compile_program(ast: &TypedAst, src: &str) -> Result<Program, Vec<QalaError>> {
    let mut cg = Codegen::new(src);
    cg.declare(ast);
    let mut errors = std::mem::take(&mut cg.errors);
    for id in 0..cg.fns.len() as u16 {
        errors.extend(cg.compile_fn(id).err());
    }
    if !errors.is_empty() {
        errors.sort_by_key(|e| (e.span().start, e.span().len));
        return Err(errors);
    }
    Ok(cg.program)
}

struct Codegen<'a> {
    program: Program,
    lines: LineIndex,
    src: &'a str,
    /// every function of the program. its place here is its chunk.
    fns: Vec<&'a TypedFnDecl>,
    fn_ids: HashMap<FnKey, u16>,
    structs: HashMap<&'a str, (u16, &'a [TypedField])>,
    enums: HashMap<&'a str, &'a [TypedVariant]>,
    variant_ids: HashMap<(String, String), u16>,
    /// functions whose chunk is finished, and the ones being worked on.
    done: HashSet<u16>,
    busy: HashSet<u16>,
    errors: Vec<QalaError>,
    /// the chunk being written, and what is known at this point in it.
    at: Work,
}

/// everything that belongs to the function being compiled.
#[derive(Default)]
struct Work {
    chunk: usize,
    scopes: Vec<Scope>,
    /// values that wait on the stack while the current expression is worked
    /// out, such as the arguments before this one.
    waiting: usize,
}

#[derive(Default)]
struct Scope {
    names: Vec<(String, u16)>,
    deferred: Vec<Deferred>,
    /// set on the scope of a loop's body.
    of_loop: Option<Loop>,
}

/// a `defer` with the names it could see where it was written. it is compiled
/// again at every way out of its scope, and by then a name may mean something
/// else.
#[derive(Clone)]
struct Deferred {
    expr: TypedExpr,
    names: Vec<(String, u16)>,
}

/// jumps that still need to know where they go.
struct Loop {
    waiting: usize,
    breaks: Vec<usize>,
    continues: Vec<usize>,
}

/// a pattern's ways to say no. a variant test leaves the value it looked at on
/// the stack when it fails, so those have to be popped.
#[derive(Default)]
struct Misses {
    with_value: Vec<usize>,
    plain: Vec<usize>,
}

impl<'a> Codegen<'a> {
    fn new(src: &'a str) -> Self {
        Codegen {
            program: Program::new(),
            lines: LineIndex::new(src),
            src,
            fns: Vec::new(),
            fn_ids: HashMap::new(),
            structs: HashMap::new(),
            enums: HashMap::new(),
            variant_ids: HashMap::new(),
            done: HashSet::new(),
            busy: HashSet::new(),
            errors: Vec::new(),
            at: Work::default(),
        }
    }

    /// number everything first, so a function can call one further down.
    fn declare(&mut self, ast: &'a TypedAst) {
        for (id, (of, name)) in (0..).zip(BUILTIN_VARIANTS) {
            let key = (of.to_string(), name.to_string());
            self.variant_ids.insert(key, id);
        }
        for item in ast {
            match item {
                TypedItem::Fn(decl) => {
                    let id = self.fns.len() as u16;
                    if id == STDLIB_FN_BASE {
                        self.errors.push(QalaError::Type {
                            span: decl.span,
                            message: format!("a program can have at most {id} functions"),
                        });
                        return;
                    }
                    let key = decl.key();
                    if key.type_name.is_none() && key.name == "main" {
                        self.program.main = Some(id as usize);
                    }
                    self.program.chunks.push(Chunk::new());
                    self.program.fn_names.push(key.to_string());
                    self.fn_ids.insert(key, id);
                    self.fns.push(decl);
                }
                TypedItem::Struct(decl) => {
                    let id = self.program.structs.len() as u16;
                    self.program.structs.push(StructInfo {
                        name: decl.name.clone(),
                        field_count: decl.fields.len() as u16,
                    });
                    self.structs.insert(&decl.name, (id, &decl.fields));
                }
                TypedItem::Enum(decl) => {
                    for variant in &decl.variants {
                        self.declare_variant(&decl.name, &variant.name);
                    }
                    self.enums.insert(&decl.name, &decl.variants);
                }
                TypedItem::Interface(_) => {}
            }
        }
    }

    fn declare_variant(&mut self, of: &str, name: &str) {
        let key = (of.to_string(), name.to_string());
        self.variant_ids
            .insert(key.clone(), self.program.enum_variant_names.len() as u16);
        self.program.enum_variant_names.push(key);
    }

    fn compile_fn(&mut self, id: u16) -> Result<(), QalaError> {
        if self.done.contains(&id) || !self.busy.insert(id) {
            return Ok(());
        }
        let decl = self.fns[id as usize];
        let outer = std::mem::replace(
            &mut self.at,
            Work {
                chunk: id as usize,
                scopes: vec![Scope::default()],
                ..Work::default()
            },
        );
        let result = self.compile_fn_body(decl);
        self.at = outer;
        self.busy.remove(&id);
        self.done.insert(id);
        // a chunk that got too big doesn't know which line to blame.
        result.map_err(|e| match e {
            QalaError::Parse { span, message } if span.len == 0 => QalaError::Parse {
                span: decl.span,
                message,
            },
            other => other,
        })
    }

    fn compile_fn_body(&mut self, decl: &TypedFnDecl) -> Result<(), QalaError> {
        for param in &decl.params {
            self.bind(&param.name)?;
        }
        let end = Span::new(decl.body.span.end().saturating_sub(1), 1);
        self.compile_block(&decl.body, true)?;
        // the body's variables can still be seen while it returns.
        let last = self.chunk().code.len();
        for local in &mut self.chunk().locals {
            local.to += usize::from(local.to == last);
        }
        self.op(Opcode::Return, self.line(end));
        self.close_scope();
        Ok(())
    }

    // ---- writing bytecode --------------------------------------------------

    fn chunk(&mut self) -> &mut Chunk {
        &mut self.program.chunks[self.at.chunk]
    }

    fn line(&self, span: Span) -> u32 {
        self.lines.location(self.src, span.start as usize).0 as u32
    }

    fn op(&mut self, op: Opcode, line: u32) {
        self.chunk().write_op(op, line);
    }

    fn op_u16(&mut self, op: Opcode, operand: u16, line: u32) {
        self.chunk().write_op(op, line);
        self.chunk().write_u16(operand, line);
    }

    fn constant(&mut self, value: ConstValue, line: u32) -> Result<(), QalaError> {
        let index = self.chunk().add_constant(value)?;
        self.op_u16(Opcode::Const, index, line);
        Ok(())
    }

    fn jump(&mut self, op: Opcode, line: u32) -> usize {
        self.chunk().emit_jump(op, line)
    }

    /// point jumps at the next instruction.
    fn land(&mut self, jumps: Vec<usize>) -> Result<(), QalaError> {
        for jump in jumps {
            self.chunk().patch_jump(jump)?;
        }
        Ok(())
    }

    // ---- names and scopes --------------------------------------------------

    /// give a name the next free slot. an empty name is for a value the program
    /// never mentions, like a loop's counter.
    fn bind(&mut self, name: &str) -> Result<u16, QalaError> {
        let slot = u16::try_from(self.chunk().locals.len()).map_err(|_| too_big("variables"))?;
        if let Some(scope) = self.at.scopes.last_mut() {
            scope.names.push((name.to_string(), slot));
        }
        let from = self.chunk().code.len();
        self.chunk().locals.push(Local {
            name: name.to_string(),
            from,
            to: from,
        });
        Ok(slot)
    }

    /// pop the top value into a new slot.
    fn bind_top(&mut self, name: &str, line: u32) -> Result<u16, QalaError> {
        let slot = self.bind(name)?;
        self.op_u16(Opcode::SetLocal, slot, line);
        let from = self.chunk().code.len();
        self.chunk().locals[slot as usize].from = from;
        Ok(slot)
    }

    /// leave the innermost scope. its names can't be seen from here on.
    fn close_scope(&mut self) -> Scope {
        let scope = self.at.scopes.pop().unwrap_or_default();
        let to = self.chunk().code.len();
        for (_, slot) in &scope.names {
            self.chunk().locals[*slot as usize].to = to;
        }
        scope
    }

    fn slot_of(&self, name: &str) -> Option<u16> {
        let scopes = self.at.scopes.iter().rev();
        scopes
            .flat_map(|scope| scope.names.iter().rev())
            .find(|(n, _)| n == name)
            .map(|(_, slot)| *slot)
    }

    /// run the defers of the innermost `depth` scopes, last one first. used on
    /// every way out, so a scope's defers can end up in the chunk several times.
    fn run_defers(&mut self, depth: usize, line: u32) -> Result<(), QalaError> {
        let from = self.at.scopes.len() - depth;
        let deferred: Vec<Deferred> = self.at.scopes[from..]
            .iter()
            .rev()
            .flat_map(|scope| scope.deferred.iter().rev().cloned())
            .collect();
        for Deferred { expr, names } in deferred {
            let seen = Scope {
                names,
                ..Scope::default()
            };
            let scopes = std::mem::replace(&mut self.at.scopes, vec![seen]);
            self.compile_expr(&expr)?;
            self.at.scopes = scopes;
            self.op(Opcode::Pop, line);
        }
        Ok(())
    }

    // ---- statements --------------------------------------------------------

    /// compile a block and leave its value on the stack, or a void when it has
    /// none. without `keep` nothing is left. returns whether the end of the
    /// block can be reached at all.
    fn compile_block(&mut self, block: &TypedBlock, keep: bool) -> Result<bool, QalaError> {
        self.at.scopes.push(Scope::default());
        let line = self.line(Span::new(block.span.end().saturating_sub(1), 1));
        let mut reached = true;
        for stmt in &block.stmts {
            if !self.compile_stmt(stmt)? {
                reached = false;
                break;
            }
        }
        if reached {
            if let Some(value) = &block.value {
                self.compile_expr(value)?;
                if !keep {
                    self.op(Opcode::Pop, self.line(value.span()));
                }
            } else if keep {
                self.constant(ConstValue::Void, line)?;
            }
            self.run_defers(1, line)?;
        }
        self.close_scope();
        Ok(reached)
    }

    /// returns whether control can go on to the next statement.
    fn compile_stmt(&mut self, stmt: &TypedStmt) -> Result<bool, QalaError> {
        let line = self.line(stmt.span());
        match stmt {
            TypedStmt::Let { name, init, .. } => {
                self.compile_expr(init)?;
                self.bind_top(name, line)?;
            }
            TypedStmt::Expr { expr, .. } => {
                self.compile_expr(expr)?;
                self.op(Opcode::Pop, line);
            }
            TypedStmt::Defer { expr, .. } => {
                let names = self
                    .at
                    .scopes
                    .iter()
                    .flat_map(|scope| scope.names.iter().cloned())
                    .collect();
                if let Some(scope) = self.at.scopes.last_mut() {
                    scope.deferred.push(Deferred {
                        expr: expr.clone(),
                        names,
                    });
                }
            }
            TypedStmt::Return { value, .. } => {
                match value {
                    Some(value) => self.compile_expr(value)?,
                    None => self.constant(ConstValue::Void, line)?,
                }
                self.run_defers(self.at.scopes.len(), line)?;
                self.op(Opcode::Return, line);
                return Ok(false);
            }
            TypedStmt::Break { .. } | TypedStmt::Continue { .. } => {
                self.leave_loop(matches!(stmt, TypedStmt::Break { .. }), stmt.span())?;
                return Ok(false);
            }
            TypedStmt::If {
                cond,
                then_block,
                else_branch,
                ..
            } => return self.compile_if(cond, then_block, else_branch.as_ref(), line),
            TypedStmt::While { cond, body, .. } => return self.compile_while(cond, body, line),
            TypedStmt::For {
                var, iter, body, ..
            } => self.compile_for(var, iter, body, line)?,
        }
        Ok(true)
    }

    fn compile_if(
        &mut self,
        cond: &TypedExpr,
        then_block: &TypedBlock,
        else_branch: Option<&TypedElseBranch>,
        line: u32,
    ) -> Result<bool, QalaError> {
        let compile_else = |cg: &mut Self| match else_branch {
            Some(TypedElseBranch::Block(block)) => cg.compile_block(block, false),
            Some(TypedElseBranch::If(stmt)) => cg.compile_stmt(stmt),
            None => Ok(true),
        };
        match cond {
            TypedExpr::Bool { value: true, .. } => return self.compile_block(then_block, false),
            TypedExpr::Bool { value: false, .. } => return compile_else(self),
            _ => {}
        }
        self.compile_expr(cond)?;
        let otherwise = self.jump(Opcode::JumpIfFalse, line);
        let then_goes_on = self.compile_block(then_block, false)?;
        let mut end = Vec::new();
        if then_goes_on && else_branch.is_some() {
            end.push(self.jump(Opcode::Jump, line));
        }
        self.land(vec![otherwise])?;
        let else_goes_on = compile_else(self)?;
        self.land(end)?;
        Ok(then_goes_on || else_goes_on)
    }

    fn compile_while(
        &mut self,
        cond: &TypedExpr,
        body: &TypedBlock,
        line: u32,
    ) -> Result<bool, QalaError> {
        let start = self.chunk().code.len();
        let mut done = Vec::new();
        let forever = matches!(cond, TypedExpr::Bool { value: true, .. });
        if !forever {
            self.compile_expr(cond)?;
            done.push(self.jump(Opcode::JumpIfFalse, line));
        }
        self.enter_loop();
        self.compile_block(body, false)?;
        let breaks = self.finish_loop(start, line)?;
        done.extend(breaks);
        let goes_on = !done.is_empty();
        self.land(done)?;
        Ok(goes_on)
    }

    /// `for x in xs`. a range counts, and never becomes an array.
    fn compile_for(
        &mut self,
        var: &str,
        iter: &TypedExpr,
        body: &TypedBlock,
        line: u32,
    ) -> Result<(), QalaError> {
        self.at.scopes.push(Scope::default());
        let get = Opcode::GetLocal;
        let mut iter = iter;
        while let TypedExpr::Paren { inner, .. } = iter {
            iter = inner;
        }
        if let TypedExpr::Range {
            start,
            end,
            inclusive,
            ..
        } = iter
        {
            self.compile_values([&**start, &**end])?;
            let end = self.bind_top("", line)?;
            let counter = self.bind_top("", line)?;
            let top = self.chunk().code.len();
            self.op_u16(get, counter, line);
            self.op_u16(get, end, line);
            self.op(if *inclusive { Opcode::Le } else { Opcode::Lt }, line);
            let mut done = vec![self.jump(Opcode::JumpIfFalse, line)];
            self.enter_loop();
            self.op_u16(get, counter, line);
            self.bind_top(var, line)?;
            self.compile_block(body, false)?;
            self.land_continues()?;
            if *inclusive {
                // the last number may be the biggest there is, so stop before
                // adding one to it.
                self.op_u16(get, counter, line);
                self.op_u16(get, end, line);
                self.op(Opcode::Eq, line);
                done.push(self.jump(Opcode::JumpIfTrue, line));
            }
            self.add_one(counter, line)?;
            done.extend(self.finish_loop(top, line)?);
            self.land(done)?;
        } else {
            self.compile_expr(iter)?;
            let array = self.bind_top("", line)?;
            self.constant(ConstValue::I64(0), line)?;
            let index = self.bind_top("", line)?;
            let top = self.chunk().code.len();
            self.op_u16(get, index, line);
            self.op_u16(get, array, line);
            self.op(Opcode::Len, line);
            self.op(Opcode::Lt, line);
            let mut done = vec![self.jump(Opcode::JumpIfFalse, line)];
            self.enter_loop();
            self.op_u16(get, array, line);
            self.op_u16(get, index, line);
            self.op(Opcode::Index, line);
            self.bind_top(var, line)?;
            self.compile_block(body, false)?;
            self.land_continues()?;
            self.add_one(index, line)?;
            done.extend(self.finish_loop(top, line)?);
            self.land(done)?;
        }
        self.close_scope();
        Ok(())
    }

    fn add_one(&mut self, slot: u16, line: u32) -> Result<(), QalaError> {
        self.op_u16(Opcode::GetLocal, slot, line);
        self.constant(ConstValue::I64(1), line)?;
        self.op(Opcode::Add, line);
        self.op_u16(Opcode::SetLocal, slot, line);
        Ok(())
    }

    fn enter_loop(&mut self) {
        self.at.scopes.push(Scope {
            of_loop: Some(Loop {
                waiting: self.at.waiting,
                breaks: Vec::new(),
                continues: Vec::new(),
            }),
            ..Scope::default()
        });
    }

    /// a `continue` goes to whatever is written next.
    fn land_continues(&mut self) -> Result<(), QalaError> {
        let continues = match self.at.scopes.last_mut().and_then(|s| s.of_loop.as_mut()) {
            Some(of_loop) => std::mem::take(&mut of_loop.continues),
            None => Vec::new(),
        };
        self.land(continues)
    }

    /// jump back to the start of a loop. returns the breaks that still have to
    /// land behind it.
    fn finish_loop(&mut self, start: usize, line: u32) -> Result<Vec<usize>, QalaError> {
        self.land_continues()?;
        self.chunk().emit_loop(start, line)?;
        let of_loop = self.close_scope().of_loop;
        Ok(of_loop.map(|l| l.breaks).unwrap_or_default())
    }

    fn leave_loop(&mut self, is_break: bool, span: Span) -> Result<(), QalaError> {
        let line = self.line(span);
        let scopes = self.at.scopes.iter().rev();
        let Some(depth) = scopes.clone().position(|scope| scope.of_loop.is_some()) else {
            return Err(internal(span, "a jump out of a loop that isn't there"));
        };
        self.run_defers(depth + 1, line)?;
        let at = self.at.scopes.len() - 1 - depth;
        let started = self.at.scopes[at].of_loop.as_ref().map_or(0, |l| l.waiting);
        // half an expression may be waiting on the stack, and nobody will come
        // back for it.
        for _ in started..self.at.waiting {
            self.op(Opcode::Pop, line);
        }
        let jump = self.jump(Opcode::Jump, line);
        if let Some(of_loop) = &mut self.at.scopes[at].of_loop {
            match is_break {
                true => of_loop.breaks.push(jump),
                false => of_loop.continues.push(jump),
            }
        }
        Ok(())
    }

    // ---- expressions -------------------------------------------------------

    /// compile several expressions so that all their values are on the stack.
    fn compile_values<'e>(
        &mut self,
        values: impl IntoIterator<Item = &'e TypedExpr>,
    ) -> Result<usize, QalaError> {
        let mut n = 0;
        for value in values {
            self.compile_expr(value)?;
            self.at.waiting += 1;
            n += 1;
        }
        self.at.waiting -= n;
        Ok(n)
    }

    /// compile an expression. it leaves one value on the stack.
    fn compile_expr(&mut self, expr: &TypedExpr) -> Result<(), QalaError> {
        let line = self.line(expr.span());
        match expr {
            TypedExpr::Int { value, .. } => self.constant(ConstValue::I64(*value), line),
            TypedExpr::Float { value, .. } => self.constant(ConstValue::F64(*value), line),
            TypedExpr::Byte { value, .. } => self.constant(ConstValue::Byte(*value), line),
            TypedExpr::Bool { value, .. } => self.constant(ConstValue::Bool(*value), line),
            TypedExpr::Str { value, .. } => self.constant(ConstValue::Str(value.clone()), line),
            TypedExpr::Local { name, span, .. } => {
                let slot = self
                    .slot_of(name)
                    .ok_or_else(|| internal(*span, &format!("no slot for `{name}`")))?;
                self.op_u16(Opcode::GetLocal, slot, line);
                Ok(())
            }
            TypedExpr::Function { key, span, .. } => {
                let id = self.fn_id(key, *span)?;
                self.constant(ConstValue::Function(id), line)
            }
            TypedExpr::Variant {
                of,
                name,
                args,
                span,
                ..
            } => {
                let id = self.variant_id(of, name, *span)?;
                let n = self.compile_values(args)?;
                self.op_u16(Opcode::MakeEnumVariant, id, line);
                self.chunk().write_u8(n as u8, line);
                Ok(())
            }
            TypedExpr::Paren { inner, .. } => self.compile_expr(inner),
            TypedExpr::Tuple { elems, .. } => {
                let n = self.compile_values(elems)?;
                self.op_u16(Opcode::MakeTuple, small(n, "tuple")?, line);
                Ok(())
            }
            TypedExpr::ArrayLit { elems, .. } => {
                let n = self.compile_values(elems)?;
                self.op_u16(Opcode::MakeArray, small(n, "array literal")?, line);
                Ok(())
            }
            TypedExpr::ArrayRepeat {
                value, count, span, ..
            } => {
                // shortcut: the value is compiled once per element, so the count
                // is a literal and small. a loop would lift both limits.
                let n = match &**count {
                    TypedExpr::Int { value, .. } if (0..=1024).contains(value) => *value as usize,
                    TypedExpr::Int { .. } => {
                        return Err(QalaError::Type {
                            span: *span,
                            message: "`[value; count]` takes a count from 0 to 1024".to_string(),
                        });
                    }
                    _ => {
                        return Err(QalaError::Type {
                            span: count.span(),
                            message:
                                "the count in `[value; count]` has to be a number, not a variable"
                                    .to_string(),
                        });
                    }
                };
                self.compile_values(std::iter::repeat_n(&**value, n))?;
                self.op_u16(Opcode::MakeArray, n as u16, line);
                Ok(())
            }
            TypedExpr::StructLit { name, fields, .. } => self.compile_struct(name, fields, line),
            TypedExpr::FieldAccess {
                obj, name, span, ..
            } => {
                self.compile_expr(obj)?;
                let index = match obj.ty() {
                    QalaType::Tuple(_) => name.parse().ok(),
                    QalaType::Named(Symbol(of)) => self
                        .structs
                        .get(of.as_str())
                        .and_then(|(_, fields)| fields.iter().position(|f| f.name == *name)),
                    _ => None,
                };
                let index = index.ok_or_else(|| internal(*span, "a field that isn't there"))?;
                self.op_u16(Opcode::Field, index as u16, line);
                Ok(())
            }
            TypedExpr::Call {
                callee, args, span, ..
            } => {
                if let TypedExpr::Function { key, span: at, .. } = &**callee {
                    let id = self.fn_id(key, *span)?;
                    let n = self.compile_values(args)?;
                    // the callee's own line, for a chain written over several.
                    let line = self.line(*at);
                    self.op_u16(Opcode::Call, id, line);
                    self.chunk().write_u8(n as u8, line);
                } else {
                    let n = self.compile_values([&**callee].into_iter().chain(args))?;
                    self.op(Opcode::CallValue, line);
                    self.chunk().write_u8((n - 1) as u8, line);
                }
                Ok(())
            }
            TypedExpr::MethodCall {
                receiver,
                name,
                args,
                ..
            } => {
                let n = self.compile_values([&**receiver].into_iter().chain(args))?;
                let name = self.chunk().add_constant(ConstValue::Str(name.clone()))?;
                self.op_u16(Opcode::CallMethod, name, line);
                self.chunk().write_u8(n as u8, line);
                Ok(())
            }
            TypedExpr::Index { obj, index, .. } => {
                self.compile_values([&**obj, &**index])?;
                self.op(Opcode::Index, line);
                Ok(())
            }
            TypedExpr::Try { expr, .. } => {
                let end = self.unwrap(expr, line)?;
                self.run_defers(self.at.scopes.len(), line)?;
                self.op(Opcode::Return, line);
                self.land(vec![end])
            }
            TypedExpr::OrElse { expr, fallback, .. } => {
                let end = self.unwrap(expr, line)?;
                self.op(Opcode::Pop, line);
                self.compile_expr(fallback)?;
                self.land(vec![end])
            }
            TypedExpr::Unary { op, operand, .. } => self.compile_unary(op, operand, expr.span()),
            TypedExpr::Binary { op, lhs, rhs, .. } => {
                self.compile_binary(op, lhs, rhs, expr.span())
            }
            TypedExpr::Range {
                start,
                end,
                inclusive,
                ..
            } => {
                self.compile_values([&**start, &**end])?;
                self.op(Opcode::MakeRange, line);
                self.chunk().write_u8(u8::from(*inclusive), line);
                Ok(())
            }
            TypedExpr::Comptime { body, span, .. } => {
                let value = self.run_now(body, *span)?;
                self.constant(value, line)
            }
            TypedExpr::Block { block, .. } => self.compile_block(block, true).map(|_| ()),
            TypedExpr::Match {
                scrutinee, arms, ..
            } => self.compile_match(scrutinee, arms, line),
            TypedExpr::Interpolation { parts, .. } => self.compile_interpolation(parts, line),
        }
    }

    fn fn_id(&self, key: &FnKey, span: Span) -> Result<u16, QalaError> {
        self.fn_ids
            .get(key)
            .copied()
            .or_else(|| stdlib::find(&key.to_string()).map(|(id, _)| id))
            .ok_or_else(|| internal(span, &format!("no function `{key}`")))
    }

    fn variant_id(&self, of: &str, name: &str, span: Span) -> Result<u16, QalaError> {
        self.variant_ids
            .get(&(of.to_string(), name.to_string()))
            .copied()
            .ok_or_else(|| internal(span, &format!("no variant `{of}.{name}`")))
    }

    /// a struct's values are stored in the order it declares them. a literal
    /// can list them in any order, and runs them in its own.
    fn compile_struct(
        &mut self,
        name: &str,
        fields: &[TypedFieldInit],
        line: u32,
    ) -> Result<(), QalaError> {
        let Some((id, declared)) = self.structs.get(name).copied() else {
            return Err(internal(Span::new(0, 0), &format!("no struct `{name}`")));
        };
        if fields
            .iter()
            .map(|f| &f.name)
            .eq(declared.iter().map(|f| &f.name))
        {
            self.compile_values(fields.iter().map(|f| &f.value))?;
        } else {
            let mut slots = HashMap::new();
            for field in fields {
                self.compile_expr(&field.value)?;
                slots.insert(&field.name, self.bind_top("", line)?);
            }
            for field in declared {
                if let Some(slot) = slots.get(&field.name) {
                    self.op_u16(Opcode::GetLocal, *slot, line);
                }
            }
        }
        self.op_u16(Opcode::MakeStruct, id, line);
        Ok(())
    }

    /// compile a `Result` or an `Option` and take out the good value. returns
    /// the jump taken when there is one. the code after it runs when there
    /// isn't, with the failure still on the stack.
    fn unwrap(&mut self, expr: &TypedExpr, line: u32) -> Result<usize, QalaError> {
        self.compile_expr(expr)?;
        let good = match expr.ty() {
            QalaType::Option(_) => SOME,
            _ => OK,
        };
        let miss = self.match_variant(good, line);
        let end = self.jump(Opcode::Jump, line);
        self.land(vec![miss])?;
        Ok(end)
    }

    /// test the value on top of the stack. when it is this variant, what it
    /// holds takes its place. when it isn't, it stays and the jump is taken.
    fn match_variant(&mut self, id: u16, line: u32) -> usize {
        self.op_u16(Opcode::MatchVariant, id, line);
        let miss = self.chunk().code.len();
        self.chunk().write_i16(0, line);
        miss
    }

    fn compile_unary(
        &mut self,
        op: &UnaryOp,
        operand: &TypedExpr,
        span: Span,
    ) -> Result<(), QalaError> {
        let line = self.line(span);
        let start = self.chunk().code.len();
        self.compile_expr(operand)?;
        let folded = match (op, self.lone_constant(start)) {
            (UnaryOp::Not, Some(ConstValue::Bool(b))) => Some(ConstValue::Bool(!b)),
            (UnaryOp::Neg, Some(ConstValue::F64(x))) => Some(ConstValue::F64(-x)),
            (UnaryOp::Neg, Some(ConstValue::I64(n))) => n.checked_neg().map(ConstValue::I64),
            _ => None,
        };
        if let Some(value) = folded {
            self.rewind(start);
            return self.constant(value, line);
        }
        let op = match op {
            UnaryOp::Not => Opcode::Not,
            UnaryOp::Neg if *operand.ty() == QalaType::F64 => Opcode::FNeg,
            UnaryOp::Neg => Opcode::Neg,
        };
        self.op(op, line);
        Ok(())
    }

    fn compile_binary(
        &mut self,
        op: &BinOp,
        lhs: &TypedExpr,
        rhs: &TypedExpr,
        span: Span,
    ) -> Result<(), QalaError> {
        let line = self.line(span);
        let start = self.chunk().code.len();
        self.compile_expr(lhs)?;
        let left = self.lone_constant(start);

        if let BinOp::And | BinOp::Or = op {
            // the right side only runs when the left one doesn't settle it.
            let settles = matches!(op, BinOp::Or);
            match left {
                Some(ConstValue::Bool(b)) if b == settles => return Ok(()),
                Some(ConstValue::Bool(_)) => {
                    self.rewind(start);
                    return self.compile_expr(rhs);
                }
                _ => {}
            }
            self.op(Opcode::Dup, line);
            let settled = self.jump(
                if settles {
                    Opcode::JumpIfTrue
                } else {
                    Opcode::JumpIfFalse
                },
                line,
            );
            self.op(Opcode::Pop, line);
            self.compile_expr(rhs)?;
            return self.land(vec![settled]);
        }

        let middle = self.chunk().code.len();
        self.at.waiting += 1;
        self.compile_expr(rhs)?;
        self.at.waiting -= 1;
        if let (Some(a), Some(b)) = (left, self.lone_constant(middle))
            && let Some(value) = fold(op, &a, &b, span)?
        {
            self.rewind(start);
            return self.constant(value, line);
        }
        // a side that can't exist takes the other one's type.
        let ty = lhs.ty().join(rhs.ty()).unwrap_or(QalaType::Unknown);
        if *op == BinOp::Add && ty == QalaType::Str {
            self.op_u16(Opcode::ConcatN, 2, line);
            return Ok(());
        }
        let float = ty == QalaType::F64;
        let pick = |int, of_float| if float { of_float } else { int };
        let op = match op {
            BinOp::Add => pick(Opcode::Add, Opcode::FAdd),
            BinOp::Sub => pick(Opcode::Sub, Opcode::FSub),
            BinOp::Mul => pick(Opcode::Mul, Opcode::FMul),
            BinOp::Div => pick(Opcode::Div, Opcode::FDiv),
            BinOp::Rem => pick(Opcode::Mod, Opcode::FMod),
            BinOp::Eq => pick(Opcode::Eq, Opcode::FEq),
            BinOp::Ne => pick(Opcode::Ne, Opcode::FNe),
            BinOp::Lt => pick(Opcode::Lt, Opcode::FLt),
            BinOp::Le => pick(Opcode::Le, Opcode::FLe),
            BinOp::Gt => pick(Opcode::Gt, Opcode::FGt),
            BinOp::Ge | BinOp::And | BinOp::Or => pick(Opcode::Ge, Opcode::FGe),
        };
        self.op(op, line);
        Ok(())
    }

    /// the constant everything since `start` comes down to, if it is just one.
    fn lone_constant(&mut self, start: usize) -> Option<ConstValue> {
        let chunk = self.chunk();
        if chunk.code.len() != start + 3 || chunk.code[start] != Opcode::Const as u8 {
            return None;
        }
        chunk
            .constants
            .get(chunk.read_u16(start + 1) as usize)
            .cloned()
    }

    /// take back what was written since `start`. only for a lone constant, or
    /// two: nothing jumps into those.
    fn rewind(&mut self, start: usize) {
        self.chunk().code.truncate(start);
        self.chunk().source_lines.truncate(start);
    }

    fn compile_interpolation(
        &mut self,
        parts: &[TypedInterpPart],
        line: u32,
    ) -> Result<(), QalaError> {
        let mut n = 0;
        for part in parts {
            match part {
                TypedInterpPart::Literal(text) if text.is_empty() => continue,
                TypedInterpPart::Literal(text) => {
                    self.constant(ConstValue::Str(text.clone()), line)?;
                }
                TypedInterpPart::Expr(expr) => {
                    self.compile_expr(expr)?;
                    if *expr.ty() != QalaType::Str {
                        self.op(Opcode::ToStr, line);
                    }
                }
            }
            n += 1;
            self.at.waiting += 1;
        }
        self.at.waiting -= n;
        match n {
            0 => self.constant(ConstValue::Str(String::new()), line),
            1 => Ok(()),
            _ => {
                self.op_u16(Opcode::ConcatN, small(n, "string")?, line);
                Ok(())
            }
        }
    }

    // ---- match -------------------------------------------------------------

    /// the value goes into a slot once, and every arm looks at it there.
    fn compile_match(
        &mut self,
        scrutinee: &TypedExpr,
        arms: &[TypedMatchArm],
        line: u32,
    ) -> Result<(), QalaError> {
        self.compile_expr(scrutinee)?;
        self.at.scopes.push(Scope::default());
        let value = self.bind_top("", line)?;
        let mut end = Vec::new();
        for arm in arms {
            let line = self.line(arm.span);
            let mut misses = Misses::default();
            self.at.scopes.push(Scope::default());
            self.compile_pattern(&arm.pattern, scrutinee.ty(), value, &mut misses, line)?;
            if let Some(guard) = &arm.guard {
                self.compile_expr(guard)?;
                misses.plain.push(self.jump(Opcode::JumpIfFalse, line));
            }
            let goes_on = match &arm.body {
                TypedMatchArmBody::Expr(expr) => self.compile_expr(expr).map(|_| true),
                TypedMatchArmBody::Block(block) => self.compile_block(block, true),
            }?;
            self.close_scope();
            if goes_on {
                end.push(self.jump(Opcode::Jump, line));
            }
            if !misses.with_value.is_empty() {
                self.land(misses.with_value)?;
                self.op(Opcode::Pop, line);
            }
            self.land(misses.plain)?;
        }
        self.close_scope();
        self.land(end)
    }

    /// test the value in `slot` against a pattern and bind its names.
    fn compile_pattern(
        &mut self,
        pattern: &Pattern,
        ty: &QalaType,
        slot: u16,
        misses: &mut Misses,
        line: u32,
    ) -> Result<(), QalaError> {
        let literal = match pattern {
            Pattern::Wildcard { .. } => return Ok(()),
            Pattern::Binding { name, .. } => {
                self.op_u16(Opcode::GetLocal, slot, line);
                self.bind_top(name, line)?;
                return Ok(());
            }
            Pattern::Variant { name, sub, span } => {
                let (of, holds) = self.variant_of(ty, name);
                let id = self.variant_id(&of, name, *span)?;
                self.op_u16(Opcode::GetLocal, slot, line);
                misses.with_value.push(self.match_variant(id, line));
                // the last value is on top.
                let mut inner = Vec::new();
                for (pattern, ty) in sub.iter().zip(&holds).rev() {
                    match pattern {
                        Pattern::Wildcard { .. } => self.op(Opcode::Pop, line),
                        Pattern::Binding { name, .. } => {
                            self.bind_top(name, line)?;
                        }
                        pattern => inner.push((pattern, ty, self.bind_top("", line)?)),
                    }
                }
                for (pattern, ty, slot) in inner.into_iter().rev() {
                    self.compile_pattern(pattern, ty, slot, misses, line)?;
                }
                return Ok(());
            }
            Pattern::Int { value, .. } => ConstValue::I64(*value),
            Pattern::Float { value, .. } => ConstValue::F64(*value),
            Pattern::Byte { value, .. } => ConstValue::Byte(*value),
            Pattern::Str { value, .. } => ConstValue::Str(value.clone()),
            Pattern::Bool { value, .. } => ConstValue::Bool(*value),
        };
        let eq = match literal {
            ConstValue::F64(_) => Opcode::FEq,
            _ => Opcode::Eq,
        };
        self.op_u16(Opcode::GetLocal, slot, line);
        self.constant(literal, line)?;
        self.op(eq, line);
        misses.plain.push(self.jump(Opcode::JumpIfFalse, line));
        Ok(())
    }

    /// the enum a type's variant belongs to, and what the variant holds.
    fn variant_of(&self, ty: &QalaType, name: &str) -> (String, Vec<QalaType>) {
        match ty {
            QalaType::Named(Symbol(of)) => {
                let variants = self.enums.get(of.as_str()).copied().unwrap_or_default();
                let holds = variants.iter().find(|v| v.name == name);
                (of.clone(), holds.map_or(Vec::new(), |v| v.fields.clone()))
            }
            QalaType::Result(ok, err) => {
                let holds = if name == "Ok" { ok } else { err };
                ("Result".to_string(), vec![(**holds).clone()])
            }
            QalaType::Option(held) => ("Option".to_string(), vec![(**held).clone()]),
            // a value that can't exist, like the error of an `Ok`. the arm is
            // never taken, but it still has to compile.
            _ => match name {
                "Ok" | "Err" => ("Result".to_string(), vec![QalaType::Never]),
                _ => ("Option".to_string(), vec![QalaType::Never]),
            },
        }
    }

    // ---- comptime ----------------------------------------------------------

    /// run a `comptime` expression now and return its value. it gets a chunk of
    /// its own, which is thrown away. the functions it calls have to be
    /// compiled first, wherever they are in the file.
    fn run_now(&mut self, body: &TypedExpr, span: Span) -> Result<ConstValue, QalaError> {
        let chunk = self.program.chunks.len();
        self.program.chunks.push(Chunk::new());
        let outer = std::mem::replace(
            &mut self.at,
            Work {
                chunk,
                scopes: vec![Scope::default()],
                ..Work::default()
            },
        );
        let line = self.line(span);
        let compiled = self.compile_expr(body);
        self.op(Opcode::Return, line);
        self.at = outer;
        let ready = compiled.and_then(|()| self.compile_callees(chunk, span));
        let result = ready.and_then(|()| {
            let program = std::mem::take(&mut self.program);
            let (value, program) = Vm::evaluate(program, chunk, COMPTIME_BUDGET);
            self.program = program;
            value.map_err(|e| match e {
                QalaError::ComptimeBudgetExceeded { .. } => {
                    QalaError::ComptimeBudgetExceeded { span }
                }
                QalaError::ComptimeResultNotConstable { type_name, .. } => {
                    QalaError::ComptimeResultNotConstable { span, type_name }
                }
                other => QalaError::Type {
                    span,
                    message: format!("{} while running this `comptime`", other.message()),
                },
            })
        });
        self.program.chunks.truncate(chunk);
        result
    }

    /// compile everything a chunk can call, all the way down.
    fn compile_callees(&mut self, chunk: usize, span: Span) -> Result<(), QalaError> {
        let mut seen = HashSet::new();
        let mut waiting = vec![chunk];
        while let Some(chunk) = waiting.pop() {
            for id in self.program.chunks[chunk].callees(&self.program) {
                if !seen.insert(id) {
                    continue;
                }
                if self.busy.contains(&id) {
                    let name = self.program.fn_name(id);
                    return Err(QalaError::Type {
                        span,
                        message: format!(
                            "this `comptime` needs `{name}`, and `{name}` can't be compiled before it"
                        ),
                    });
                }
                self.compile_fn(id)?;
                waiting.push(id as usize);
            }
        }
        Ok(())
    }
}

/// work out an operator on two constants. `None` leaves it to the VM, which is
/// also where a division by zero gets its error.
fn fold(
    op: &BinOp,
    a: &ConstValue,
    b: &ConstValue,
    span: Span,
) -> Result<Option<ConstValue>, QalaError> {
    use ConstValue::{Bool, F64, I64, Str};
    use std::cmp::Ordering;
    let compare = |ordering: Option<Ordering>| {
        Some(Bool(match op {
            BinOp::Eq => ordering == Some(Ordering::Equal),
            BinOp::Ne => ordering != Some(Ordering::Equal),
            BinOp::Lt => ordering == Some(Ordering::Less),
            BinOp::Le => matches!(ordering, Some(Ordering::Less | Ordering::Equal)),
            BinOp::Gt => ordering == Some(Ordering::Greater),
            BinOp::Ge => matches!(ordering, Some(Ordering::Greater | Ordering::Equal)),
            _ => return None,
        }))
    };
    Ok(match (a, b) {
        (I64(a), I64(b)) => {
            let result = match op {
                BinOp::Add => a.checked_add(*b),
                BinOp::Sub => a.checked_sub(*b),
                BinOp::Mul => a.checked_mul(*b),
                BinOp::Div | BinOp::Rem if *b == 0 => return Ok(None),
                BinOp::Div => a.checked_div(*b),
                BinOp::Rem => a.checked_rem(*b),
                _ => return Ok(compare(Some(a.cmp(b)))),
            };
            Some(I64(result.ok_or(QalaError::IntegerOverflow {
                span,
                op: op.clone(),
                lhs: *a,
                rhs: *b,
            })?))
        }
        (F64(a), F64(b)) => match op {
            BinOp::Add => Some(F64(a + b)),
            BinOp::Sub => Some(F64(a - b)),
            BinOp::Mul => Some(F64(a * b)),
            BinOp::Div => Some(F64(a / b)),
            BinOp::Rem => Some(F64(a % b)),
            _ => compare(a.partial_cmp(b)),
        },
        (Str(a), Str(b)) if *op == BinOp::Add => Some(Str(format!("{a}{b}"))),
        (Str(a), Str(b)) => compare(Some(a.cmp(b))),
        (Bool(a), Bool(b)) => compare(Some(a.cmp(b))),
        (ConstValue::Byte(a), ConstValue::Byte(b)) => compare(Some(a.cmp(b))),
        _ => None,
    })
}

/// a count that has to fit in two bytes of bytecode.
fn small(n: usize, what: &str) -> Result<u16, QalaError> {
    u16::try_from(n).map_err(|_| QalaError::Parse {
        span: Span::new(0, 0),
        message: format!("this {what} has {n} parts, and the limit is 65535"),
    })
}

fn too_big(what: &str) -> QalaError {
    QalaError::Parse {
        span: Span::new(0, 0),
        message: format!("this function has too many {what}, and the limit is 65535"),
    }
}

/// something the checker should have caught. it is still an ordinary error,
/// because a panic would take the browser tab down with it.
fn internal(span: Span, what: &str) -> QalaError {
    QalaError::Type {
        span,
        message: format!("internal error in the compiler: {what}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexer::Lexer;
    use crate::parser::Parser;
    use crate::typechecker::check_program;

    fn compile(src: &str) -> Result<Program, Vec<QalaError>> {
        let tokens = Lexer::tokenize(src).expect("lexes");
        let ast = Parser::parse(&tokens).expect("parses");
        let (typed, errors, _) = check_program(&ast, src);
        assert!(errors.is_empty(), "{errors:?}");
        compile_program(&typed, src)
    }

    /// the opcodes and operands of `main`, without offsets and lines.
    fn listing(src: &str) -> Vec<String> {
        let program = compile(src).unwrap_or_else(|e| panic!("{e:?}"));
        let main = &program.chunks[program.main.expect("a main")];
        main.disassemble(&program)
            .lines()
            .map(|line| {
                let line = line.split(" ; line").next().unwrap_or("");
                let words: Vec<&str> = line.split_whitespace().skip(1).collect();
                words.join(" ")
            })
            .collect()
    }

    fn first_error(src: &str) -> String {
        compile(src).expect_err("doesn't compile")[0].message()
    }

    #[test]
    fn constants_are_worked_out_by_the_compiler() {
        for (expr, value) in [
            ("1 + 2 * 3", "7"),
            ("-(4 - 6)", "2"),
            ("7 % 4 == 3 && !false", "true"),
            ("1.5 * 2.0 > 2.9", "true"),
            ("\"a\" + \"b\"", "'ab'"),
        ] {
            let src = format!("fn main() {{ let _ = {expr} }}");
            assert_eq!(listing(&src)[0], format!("CONST {value}"), "{expr}");
            assert_eq!(listing(&src)[1], "SET_LOCAL 0 _", "{expr}");
        }
        assert_eq!(
            first_error("fn main() { let _ = 9223372036854775807 + 1 }"),
            "integer overflow: 9223372036854775807 + 1 does not fit in i64"
        );
        // left for the VM, so the error comes when the line runs.
        assert!(listing("fn main() { let _ = 1 / 0 }").contains(&"DIV".to_string()));
    }

    #[test]
    fn a_branch_that_never_runs_is_left_out() {
        let main =
            listing("fn main() is io { if false { println(\"a\") } else { println(\"b\") } }");
        assert!(main.contains(&"CONST 'b'".to_string()));
        assert!(!main.contains(&"CONST 'a'".to_string()));
    }

    #[test]
    fn comptime_leaves_only_its_answer() {
        let src = "fn main() { let _ = comptime fib(15) }
                   fn fib(n: i64) -> i64 is pure {
                       if n < 2 { return n }
                       fib(n - 1) + fib(n - 2)
                   }";
        assert_eq!(listing(src)[0], "CONST 610");
    }

    #[test]
    fn a_comptime_that_goes_wrong_is_a_compile_error() {
        let with = |body: &str, function: &str| {
            first_error(&format!(
                "fn main() {{ let _ = comptime {body} }} {function}"
            ))
        };
        assert_eq!(
            with("half(1)", "fn half(n: i64) -> i64 { n / 0 }"),
            "division by zero while running this `comptime`"
        );
        assert_eq!(
            with("spin()", "fn spin() -> i64 { while true { } }"),
            "comptime evaluation exceeded 100000-instruction budget"
        );
        assert_eq!(
            with("ask()", "fn ask() -> i64 { comptime ask() }"),
            "this `comptime` needs `ask`, and `ask` can't be compiled before it"
        );
    }

    #[test]
    fn a_function_too_big_for_the_bytecode_is_an_error() {
        let many = |n: usize| vec!["1"; n].join(", ");
        let src = format!("fn main() {{ let _ = [{}] }}", many(70_000));
        assert!(first_error(&src).contains("limit"));
        let body = "let _ = [1, 2, 3]\n".repeat(4_000);
        let src = format!("fn main() {{ while len(\"\") == 0 {{ {body} }} }}");
        assert!(first_error(&src).contains("too"), "{}", first_error(&src));
    }

    #[test]
    fn the_same_source_always_gives_the_same_bytecode() {
        let src = "enum E { A, B(i64) } struct S { x: i64 }
                   fn S.get(self) -> i64 { self.x }
                   fn main() { let s = S { x: 1 } let _ = match B(s.get()) { A => 0, B(n) => n } }";
        let main = |_| compile(src).expect("compiles").disassemble();
        let all: Vec<String> = (0..5).map(main).collect();
        assert!(all.windows(2).all(|pair| pair[0] == pair[1]));
    }
}
