//! statements and blocks.

use super::{Backend, Loop, epilogue, unsupported};
use crate::errors::QalaError;
use crate::typed_ast::{TypedBlock, TypedElseBranch, TypedExpr, TypedStmt};

impl Backend {
    /// a block's value ends up in `x0`, if it has one.
    pub(super) fn block(&mut self, block: &TypedBlock) -> Result<(), QalaError> {
        self.open_scope();
        for stmt in &block.stmts {
            self.stmt(stmt)?;
        }
        if let Some(value) = &block.value {
            self.expr(value)?;
        }
        self.close_scope();
        Ok(())
    }

    fn stmt(&mut self, stmt: &TypedStmt) -> Result<(), QalaError> {
        match stmt {
            TypedStmt::Let { name, init, .. } => {
                self.expr(init)?;
                let slot = self.claim();
                self.insn(&format!("str     x0, [x29, {slot}]"), name);
                self.name(name, slot);
                Ok(())
            }
            TypedStmt::Expr { expr, .. } => self.expr(expr),
            TypedStmt::Return { value, .. } => {
                if let Some(value) = value {
                    self.expr(value)?;
                }
                let end = epilogue(&self.at.name);
                self.insn(&format!("b       {end}"), "");
                Ok(())
            }
            TypedStmt::Break { span } | TypedStmt::Continue { span } => {
                let is_break = matches!(stmt, TypedStmt::Break { .. });
                let to = self.at.loops.last().map(|l| {
                    let to = if is_break { &l.end } else { &l.continue_at };
                    to.clone()
                });
                let to = to.ok_or_else(|| unsupported(*span, "this outside a loop"))?;
                self.insn(&format!("b       {to}"), "");
                Ok(())
            }
            TypedStmt::If {
                cond,
                then_block,
                else_branch,
                ..
            } => self.if_else(cond, then_block, else_branch.as_ref()),
            TypedStmt::While { cond, body, .. } => self.while_loop(cond, body),
            TypedStmt::For {
                var, iter, body, ..
            } => self.for_loop(var, iter, body),
            TypedStmt::Defer { span, .. } => Err(unsupported(*span, "`defer`")),
        }
    }

    fn if_else(
        &mut self,
        cond: &TypedExpr,
        then_block: &TypedBlock,
        else_branch: Option<&TypedElseBranch>,
    ) -> Result<(), QalaError> {
        let end = self.new_label("if_end");
        let otherwise = match else_branch {
            Some(_) => self.new_label("else"),
            None => end.clone(),
        };
        self.expr(cond)?;
        self.insn(&format!("cbz     x0, {otherwise}"), "");
        self.block(then_block)?;
        if let Some(branch) = else_branch {
            self.insn(&format!("b       {end}"), "");
            self.label(&otherwise);
            match branch {
                TypedElseBranch::Block(block) => self.block(block)?,
                TypedElseBranch::If(stmt) => self.stmt(stmt)?,
            }
        }
        self.label(&end);
        Ok(())
    }

    fn while_loop(&mut self, cond: &TypedExpr, body: &TypedBlock) -> Result<(), QalaError> {
        let start = self.new_label("while_body");
        let test = self.new_label("while_test");
        let end = self.new_label("while_end");
        self.insn(&format!("b       {test}"), "");
        self.label(&start);
        self.loop_body(body, &test, &end)?;
        self.label(&test);
        self.expr(cond)?;
        self.insn(&format!("cbnz    x0, {start}"), "");
        self.label(&end);
        Ok(())
    }

    fn for_loop(
        &mut self,
        var: &str,
        iter: &TypedExpr,
        body: &TypedBlock,
    ) -> Result<(), QalaError> {
        let mut iter = iter;
        while let TypedExpr::Paren { inner, .. } = iter {
            iter = inner;
        }
        let TypedExpr::Range {
            start: first,
            end: last,
            inclusive,
            ..
        } = iter
        else {
            return Err(unsupported(iter.span(), "loops over anything but a range"));
        };
        self.open_scope();
        self.expr(first)?;
        let counter = self.claim();
        self.insn(&format!("str     x0, [x29, {counter}]"), var);
        self.expr(last)?;
        let last = self.claim();
        self.insn(&format!("str     x0, [x29, {last}]"), "last");
        // from here on, because the bounds can't see it.
        self.name(var, counter);

        let start = self.new_label("for_body");
        let next = self.new_label("for_next");
        let test = self.new_label("for_test");
        let end = self.new_label("for_end");
        self.insn(&format!("b       {test}"), "");
        self.label(&start);
        self.loop_body(body, &next, &end)?;
        self.label(&next);
        self.insn(&format!("ldr     x0, [x29, {counter}]"), var);
        if *inclusive {
            // the last number may be the biggest there is, so stop before
            // adding one to it.
            self.insn(&format!("ldr     x9, [x29, {last}]"), "last");
            self.insn("cmp     x0, x9", "");
            self.insn(&format!("b.eq    {end}"), "");
        }
        self.insn("add     x0, x0, 1", "");
        self.insn(&format!("str     x0, [x29, {counter}]"), var);
        self.label(&test);
        self.insn(&format!("ldr     x0, [x29, {counter}]"), var);
        self.insn(&format!("ldr     x9, [x29, {last}]"), "last");
        self.insn("cmp     x0, x9", "");
        let branch = if *inclusive { "b.le" } else { "b.lt" };
        self.insn(&format!("{branch}    {start}"), "");
        self.label(&end);
        self.close_scope();
        Ok(())
    }

    fn loop_body(
        &mut self,
        body: &TypedBlock,
        continue_at: &str,
        end: &str,
    ) -> Result<(), QalaError> {
        self.at.loops.push(Loop {
            continue_at: continue_at.to_string(),
            end: end.to_string(),
        });
        self.block(body)?;
        self.at.loops.pop();
        Ok(())
    }
}
