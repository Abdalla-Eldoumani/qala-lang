//! the type checker. [`check`] gives every expression a type, reports what
//! doesn't fit, and hands the code generators a tree where every name has been
//! looked up.
//!
//! it goes over a program twice: once for the names of types and functions, so
//! they can be used above the line that declares them, and once for the bodies.
//! after a mistake it carries on with [`QalaType::Unknown`], which fits
//! everywhere, so one typo doesn't turn into twenty errors.
//!
//! while it reads a body it also writes down every call and what the call can
//! do. `effects.rs` works out the rest from that list.

use crate::ast::{self, BinOp, Expr, Pattern, Stmt, UnaryOp};
use crate::effects::{Body, Call, EffectSet, Effects, Flow, FnKey, Latent};
use crate::errors::QalaError;
use crate::parser::MAX_DEPTH;
use crate::span::{LineIndex, Span};
use crate::stdlib::{self, Builtin};
use crate::typed_ast::*;
use crate::types::{QalaType, Symbol};
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// something worth knowing that doesn't stop the program from compiling.
#[derive(Debug, Clone, PartialEq)]
pub struct QalaWarning {
    /// `unused_var`, `unreachable_code`, `unmatched_defer`, `shadowed_var`,
    /// `redundant_annotation` or `overlapping_guards`. a line that says
    /// `// qala: allow(unused_var)` turns it off for the line below.
    pub category: String,
    pub message: String,
    pub span: Span,
    pub note: Option<String>,
}

/// everything the checker found out about a program.
pub struct Checked {
    pub typed: TypedAst,
    pub errors: Vec<QalaError>,
    pub warnings: Vec<QalaWarning>,
    pub effects: Effects,
}

pub fn check(ast: &ast::Ast, src: &str) -> Checked {
    let mut c = Checker::new(src);
    c.declare_types(ast);
    for item in ast {
        c.collect_type(item);
    }
    for item in ast {
        if let ast::Item::Fn(d) = item {
            c.collect_fn(d);
        }
    }
    c.detect_recursive_structs();
    let mut typed: TypedAst = ast.iter().map(|item| c.check_item(item)).collect();

    let effects = Effects::work_out(std::mem::take(&mut c.bodies));
    c.errors.extend(effects.broken_promises());
    c.errors.extend(effects.misplaced(&c.flows));
    c.errors.extend(effects.impure(&c.at_compile_time));
    for item in &mut typed {
        if let TypedItem::Fn(f) = item {
            f.effect = effects.does(&f.key());
        }
    }
    c.errors.sort_by_key(|e| (e.span().start, e.span().len));
    c.warnings.sort_by_key(|w| (w.span.start, w.span.len));
    Checked {
        typed,
        errors: c.errors,
        warnings: c.warnings,
        effects,
    }
}

/// [`check`], for callers that only want the tree and the messages.
pub fn check_program(ast: &ast::Ast, src: &str) -> (TypedAst, Vec<QalaError>, Vec<QalaWarning>) {
    let checked = check(ast, src);
    (checked.typed, checked.errors, checked.warnings)
}

// ---- what a program declares -----------------------------------------------

struct TypeInfo {
    span: Span,
    decl: TypeDecl,
}

enum TypeDecl {
    /// fields by name, in order.
    Struct(Vec<(String, QalaType)>),
    /// variants by name, with what each one holds.
    Enum(Vec<(String, Vec<QalaType>)>),
    Interface(Vec<Method>),
}

/// a method an interface asks for.
struct Method {
    name: String,
    params: Vec<QalaType>,
    returns: QalaType,
    says: Option<EffectSet>,
}

/// a function's signature. `self` isn't one of the parameters.
#[derive(Clone)]
struct Signature {
    takes_self: bool,
    params: Vec<Param>,
    returns: QalaType,
    says: Option<EffectSet>,
    span: Span,
}

#[derive(Clone)]
struct Param {
    ty: QalaType,
    /// the literal to use when a call leaves the argument out.
    default: Option<Expr>,
}

struct Local {
    ty: QalaType,
    span: Span,
    used: bool,
    /// parameters, loop variables and names in patterns are allowed to go
    /// unused. a `let` isn't.
    may_be_unused: bool,
}

/// where the expression being checked runs. `return`, `?`, `break` and
/// `continue` only make sense in an ordinary body.
#[derive(Clone, Copy, PartialEq)]
enum Place {
    Body,
    Defer,
    Comptime,
}

struct Checker<'src> {
    src: &'src str,
    lines: LineIndex,
    types: BTreeMap<String, TypeInfo>,
    fns: HashMap<FnKey, Signature>,
    errors: Vec<QalaError>,
    warnings: Vec<QalaWarning>,
    /// the warnings each line asked not to hear about.
    allow: HashMap<usize, BTreeSet<String>>,

    /// the names in scope, innermost last.
    scopes: Vec<HashMap<String, Local>>,
    /// the locals around a `comptime`, which don't exist yet when it runs.
    out_of_reach: Vec<HashMap<String, Local>>,
    place: Place,
    /// what the function being checked returns.
    returns: QalaType,
    /// one entry per loop around the current line: whether a `break` leaves it.
    loops: Vec<bool>,
    depth: u32,
    /// set when the type an expression is wanted as decided something about it,
    /// like what a `None` would hold. such an annotation isn't redundant.
    guided: bool,

    /// the calls of the function being checked, and of every function so far.
    calls: Vec<Call>,
    bodies: Vec<Body>,
    flows: Vec<Flow>,
    at_compile_time: Vec<Call>,
}

/// what goes along when a value moves from one type to another: the function
/// values inside it, with what the new place allows them to do.
#[derive(Default)]
struct Moves {
    values: Vec<Move>,
    /// the interface that isn't met, when that is why the move fails.
    unmet: Option<Unmet>,
    /// type and interface pairs being looked at. two interfaces can mention
    /// each other, so a pair counts as met while it is being checked.
    assumed: Vec<(String, String)>,
}

struct Move {
    /// the method an interface needs. `None` for a value.
    name: Option<String>,
    from: Latent,
    into: Latent,
    place: String,
    /// see [`Flow::is_argument`].
    is_argument: bool,
}

struct Unmet {
    ty: String,
    interface: String,
    missing: Vec<String>,
    mismatched: Vec<(String, String, String)>,
}

impl<'src> Checker<'src> {
    fn new(src: &'src str) -> Self {
        Checker {
            src,
            lines: LineIndex::new(src),
            types: BTreeMap::new(),
            fns: HashMap::new(),
            errors: Vec::new(),
            warnings: Vec::new(),
            allow: scan_allow_directives(src),
            scopes: Vec::new(),
            out_of_reach: Vec::new(),
            place: Place::Body,
            returns: QalaType::Void,
            loops: Vec::new(),
            depth: 0,
            guided: false,
            calls: Vec::new(),
            bodies: Vec::new(),
            flows: Vec::new(),
            at_compile_time: Vec::new(),
        }
    }

    fn type_error(&mut self, span: Span, message: impl Into<String>) {
        self.errors.push(QalaError::Type {
            span,
            message: message.into(),
        });
    }

    /// `expected i64, found str`, unless what was found is already an error.
    fn mismatch(&mut self, span: Span, expected: impl Into<String>, found: &QalaType) {
        if *found != QalaType::Unknown {
            self.errors.push(QalaError::TypeMismatch {
                span,
                expected: expected.into(),
                found: found.display(),
            });
        }
    }

    fn warn(&mut self, category: &str, message: String, span: Span, note: Option<String>) {
        let line = self.lines.location(self.src, span.start as usize).0;
        if self
            .allow
            .get(&line)
            .is_some_and(|off| off.contains(category))
        {
            return;
        }
        self.warnings.push(QalaWarning {
            category: category.to_string(),
            message,
            span,
            note,
        });
    }

    // ---- first pass: names -------------------------------------------------

    /// put every type's name down before looking at any field, so types can
    /// mention each other in any order.
    fn declare_types(&mut self, ast: &ast::Ast) {
        for item in ast {
            let (kind, name, span, decl) = match item {
                ast::Item::Struct(d) => ("struct", &d.name, d.span, TypeDecl::Struct(Vec::new())),
                ast::Item::Enum(d) => ("enum", &d.name, d.span, TypeDecl::Enum(Vec::new())),
                ast::Item::Interface(d) => (
                    "interface",
                    &d.name,
                    d.span,
                    TypeDecl::Interface(Vec::new()),
                ),
                ast::Item::Fn(_) => continue,
            };
            if matches!(name.as_str(), "Option" | "Result" | "FileHandle") {
                self.type_error(
                    span,
                    format!("`{name}` is a built-in type, so the {kind} needs another name"),
                );
            } else if self.types.contains_key(name) {
                self.type_error(span, format!("duplicate {kind} definition `{name}`"));
            } else {
                self.types.insert(name.clone(), TypeInfo { span, decl });
            }
        }
    }

    /// fill in the fields, variants or methods of a declared type.
    fn collect_type(&mut self, item: &ast::Item) {
        let (name, span, decl) = match item {
            ast::Item::Fn(_) => return,
            ast::Item::Struct(d) => {
                self.no_repeats("field", d.fields.iter().map(|f| (&f.name, f.span)));
                let fields = d
                    .fields
                    .iter()
                    .map(|f| (f.name.clone(), self.resolve_type(&f.ty)))
                    .collect();
                (&d.name, d.span, TypeDecl::Struct(fields))
            }
            ast::Item::Enum(d) => {
                self.no_repeats("variant", d.variants.iter().map(|v| (&v.name, v.span)));
                let mut variants = Vec::new();
                for v in &d.variants {
                    if is_builtin_variant(&v.name) {
                        self.type_error(
                            v.span,
                            format!(
                                "`{}` is a built-in variant, so this one needs another name",
                                v.name
                            ),
                        );
                    }
                    if v.fields.len() > 255 {
                        self.type_error(v.span, "a variant can hold at most 255 values");
                    }
                    let fields = v.fields.iter().map(|t| self.resolve_type(t)).collect();
                    variants.push((v.name.clone(), fields));
                }
                (&d.name, d.span, TypeDecl::Enum(variants))
            }
            ast::Item::Interface(d) => {
                self.no_repeats("method", d.methods.iter().map(|m| (&m.name, m.span)));
                let mut methods = Vec::new();
                for m in &d.methods {
                    if !m.params.first().is_some_and(|p| p.is_self) {
                        self.type_error(
                            m.span,
                            format!("`{}` needs `self` as its first parameter", m.name),
                        );
                    }
                    methods.push(Method {
                        name: m.name.clone(),
                        params: m
                            .params
                            .iter()
                            .filter_map(|p| p.ty.as_ref())
                            .map(|t| self.resolve_type(t))
                            .collect(),
                        returns: self.resolve_return(&m.ret_ty),
                        says: m.effect,
                    });
                }
                (&d.name, d.span, TypeDecl::Interface(methods))
            }
        };
        // the first definition of a name is the one that counts.
        if let Some(info) = self.types.get_mut(name)
            && info.span == span
        {
            info.decl = decl;
        }
    }

    fn no_repeats<'a>(&mut self, what: &str, names: impl Iterator<Item = (&'a String, Span)>) {
        let mut seen = BTreeSet::new();
        for (name, span) in names {
            if !seen.insert(name) {
                self.type_error(span, format!("duplicate {what} `{name}`"));
            }
        }
    }

    fn collect_fn(&mut self, d: &ast::FnDecl) {
        match &d.type_name {
            Some(ty) => match self.types.get(ty).map(|info| &info.decl) {
                Some(TypeDecl::Struct(_) | TypeDecl::Enum(_)) => {}
                Some(TypeDecl::Interface(_)) => self.type_error(
                    d.span,
                    format!("`{ty}` is an interface, and a method belongs to a struct or an enum"),
                ),
                None => self.errors.push(QalaError::UnknownType {
                    span: d.span,
                    name: ty.clone(),
                }),
            },
            None if is_builtin_variant(&d.name) => self.type_error(
                d.span,
                format!(
                    "`{}` is a built-in variant, so the function needs another name",
                    d.name
                ),
            ),
            None => {
                if let Some(owner) = self.enums_with(&d.name).first() {
                    let message = format!("`{}` is already a variant of `{owner}`", d.name);
                    self.type_error(d.span, message);
                }
            }
        }
        let mut params: Vec<Param> = Vec::new();
        for p in d.params.iter().filter(|p| !p.is_self) {
            let ty = match &p.ty {
                Some(ty) => self.resolve_type(ty),
                None => QalaType::Unknown,
            };
            match &p.default {
                Some(value) if !is_literal(value) => {
                    self.type_error(value.span(), "a default value has to be a literal");
                }
                None if params.last().is_some_and(|p| p.default.is_some()) => self.type_error(
                    p.span,
                    format!(
                        "`{}` comes after a parameter with a default, so it needs one too",
                        p.name
                    ),
                ),
                _ => {}
            }
            params.push(Param {
                ty,
                default: p.default.clone(),
            });
        }
        if d.type_name.is_none() && d.name == "main" && !d.params.is_empty() {
            self.type_error(d.span, "`main` can't take parameters");
        }
        let signature = Signature {
            takes_self: d.params.first().is_some_and(|p| p.is_self),
            params,
            returns: self.resolve_return(&d.ret_ty),
            says: d.effect,
            span: d.span,
        };
        match self.fns.entry(key_of(d)) {
            Entry::Occupied(known) => {
                let message = format!("duplicate function definition `{}`", known.key());
                self.type_error(d.span, message);
            }
            Entry::Vacant(free) => {
                free.insert(signature);
            }
        }
    }

    fn resolve_return(&mut self, ty: &Option<ast::TypeExpr>) -> QalaType {
        ty.as_ref().map_or(QalaType::Void, |t| self.resolve_type(t))
    }

    fn resolve_type(&mut self, ty: &ast::TypeExpr) -> QalaType {
        use ast::TypeExpr;
        match ty {
            TypeExpr::Primitive { kind, .. } => QalaType::from_prim_type(kind),
            TypeExpr::Array { elem, size, .. } => {
                QalaType::Array(Box::new(self.resolve_type(elem)), Some(*size as usize))
            }
            TypeExpr::DynArray { elem, .. } => {
                QalaType::Array(Box::new(self.resolve_type(elem)), None)
            }
            TypeExpr::Tuple { elems, .. } => {
                QalaType::Tuple(elems.iter().map(|e| self.resolve_type(e)).collect())
            }
            TypeExpr::Fn {
                params,
                ret,
                effect,
                ..
            } => QalaType::Function {
                params: params.iter().map(|p| self.resolve_type(p)).collect(),
                returns: Box::new(self.resolve_type(ret)),
                effect: effect.map_or(Latent::unsaid(), Latent::known),
            },
            TypeExpr::Named { name, .. } if name == "FileHandle" => QalaType::FileHandle,
            TypeExpr::Named { name, .. } if self.types.contains_key(name) => {
                QalaType::Named(Symbol(name.clone()))
            }
            TypeExpr::Named { name, span } => match name.as_str() {
                "Result" | "Option" => self.wrong_type_args(name, *span),
                _ => {
                    self.errors.push(QalaError::UnknownType {
                        span: *span,
                        name: name.clone(),
                    });
                    QalaType::Unknown
                }
            },
            TypeExpr::Generic { name, args, span } => match (name.as_str(), &args[..]) {
                ("Result", [ok, err]) => QalaType::Result(
                    Box::new(self.resolve_type(ok)),
                    Box::new(self.resolve_type(err)),
                ),
                ("Option", [held]) => QalaType::Option(Box::new(self.resolve_type(held))),
                ("Result" | "Option", _) => self.wrong_type_args(name, *span),
                _ => {
                    self.type_error(*span, format!("unknown generic type `{name}`"));
                    QalaType::Unknown
                }
            },
        }
    }

    fn wrong_type_args(&mut self, name: &str, span: Span) -> QalaType {
        let needs = match name {
            "Result" => "two type arguments",
            _ => "one type argument",
        };
        self.type_error(span, format!("{name} requires {needs}"));
        QalaType::Unknown
    }
}

// ---- recursive struct detection -------------------------------------------

impl<'src> Checker<'src> {
    /// detect every cycle in the by-value struct graph and emit one
    /// [`QalaError::RecursiveStructByValue`] per cycle.
    ///
    /// implementation: Tarjan's strongly-connected-components algorithm on the
    /// adjacency built from each struct's by-value field-type targets. an SCC
    /// of size > 1 or a singleton with a self-edge is a cycle. the cycle's
    /// lexicographically-smallest struct name is the head; the path walks the
    /// cycle starting and ending at the head so the message reads as a closed
    /// loop when joined with arrows (`A -> B -> A`).
    ///
    /// "by value" excludes `Option<_>`, `Result<_, _>`, dynamic arrays (`[T]`,
    /// stored Some-with-no-length), and zero-size fixed arrays. fixed arrays
    /// of size > 0 and tuples DO carry their element types by value, so they
    /// contribute edges.
    fn detect_recursive_structs(&mut self) {
        // in alphabetical order, so the same program always gets the same
        // error.
        let structs: BTreeMap<&String, &Vec<(String, QalaType)>> = self
            .types
            .iter()
            .filter_map(|(name, info)| match &info.decl {
                TypeDecl::Struct(fields) => Some((name, fields)),
                _ => None,
            })
            .collect();
        let order: Vec<String> = structs.keys().map(|name| name.to_string()).collect();

        // adjacency: struct name -> sorted list of by-value struct neighbours.
        let mut adj: HashMap<String, Vec<String>> = HashMap::new();
        for name in &order {
            let mut targets: BTreeSet<String> = BTreeSet::new();
            for (_, ty) in structs[name] {
                collect_by_value_targets(ty, &mut targets);
            }
            let neighbours: Vec<String> = targets
                .into_iter()
                .filter(|n| structs.contains_key(n))
                .collect();
            adj.insert(name.clone(), neighbours);
        }

        // Tarjan SCC.
        let sccs = tarjan_scc(&order, &adj);

        for scc in sccs {
            // a singleton SCC is a cycle iff there is a self-edge.
            let is_cycle = scc.len() > 1
                || (scc.len() == 1
                    && adj
                        .get(&scc[0])
                        .map(|v| v.contains(&scc[0]))
                        .unwrap_or(false));
            if !is_cycle {
                continue;
            }
            // the head is the lexicographically smallest name in the SCC.
            let head = scc.iter().min().cloned().unwrap_or_else(|| scc[0].clone());
            // build the path by DFS from head along the SCC's adjacency
            // until we return to head. for a self-loop the path is `[head,
            // head]`.
            let scc_set: BTreeSet<String> = scc.iter().cloned().collect();
            let mut path: Vec<String> = vec![head.clone()];
            let mut current = head.clone();
            // bounded by scc.len() + 1 -- a cycle of N nodes returns to head
            // in N steps.
            for _ in 0..=scc.len() {
                let next: Option<String> = adj
                    .get(&current)
                    .and_then(|nbrs| nbrs.iter().filter(|n| scc_set.contains(*n)).min().cloned());
                let Some(next_name) = next else {
                    break;
                };
                path.push(next_name.clone());
                if next_name == head {
                    break;
                }
                current = next_name;
            }
            // span: the head struct's declaration site.
            let span = self
                .types
                .get(&head)
                .map(|info| info.span)
                .unwrap_or(Span::new(0, 0));
            self.errors
                .push(QalaError::RecursiveStructByValue { span, path });
        }
    }
}

/// collect the names of every "by value" struct reachable from a type, for the
/// recursive-struct-by-value detector. tuples and fixed arrays of nonzero size
/// pass their element type through unchanged; dynamic arrays, `Option`,
/// `Result`, function types, zero-sized fixed arrays, and primitives are all
/// "by reference" (or carry no struct names) and contribute nothing.
fn collect_by_value_targets(ty: &QalaType, out: &mut BTreeSet<String>) {
    match ty {
        QalaType::Named(Symbol(name)) => {
            out.insert(name.clone());
        }
        QalaType::Tuple(elems) => {
            for e in elems {
                collect_by_value_targets(e, out);
            }
        }
        QalaType::Array(inner, Some(n)) if *n > 0 => {
            collect_by_value_targets(inner, out);
        }
        // dynamic arrays, zero-size fixed arrays, function types, Option,
        // Result, FileHandle, primitives, Unknown -- none of these carry the
        // contained type by value at the struct-layout level.
        _ => {}
    }
}

/// Tarjan's strongly-connected-components algorithm, iterative form.
///
/// returns the list of SCCs in the order Tarjan emits them (reverse
/// topological -- leaves first). each SCC is a `Vec<String>` of node names.
/// the caller iterates the SCCs in the order returned; for cycle reporting
/// the per-SCC head is chosen as the lexicographically smallest name, so the
/// emit order is by Tarjan's discovery, not by name.
///
/// the adjacency lists are expected to be sorted (callers iterate them in
/// determined order). nodes is the universe in alphabetical order, so the
/// traversal is reproducible across runs.
fn tarjan_scc(nodes: &[String], adj: &HashMap<String, Vec<String>>) -> Vec<Vec<String>> {
    // node -> Tarjan index, lowlink, on-stack flag.
    let mut index_of: HashMap<String, u32> = HashMap::new();
    let mut lowlink: HashMap<String, u32> = HashMap::new();
    let mut on_stack: HashMap<String, bool> = HashMap::new();
    let mut stack: Vec<String> = Vec::new();
    let mut next_index: u32 = 0;
    let mut sccs: Vec<Vec<String>> = Vec::new();

    // iterative DFS: each Frame tracks where we are in the children list.
    struct Frame {
        node: String,
        next_child: usize,
    }

    for root in nodes {
        if index_of.contains_key(root) {
            continue;
        }
        // begin a DFS rooted at `root`.
        index_of.insert(root.clone(), next_index);
        lowlink.insert(root.clone(), next_index);
        next_index += 1;
        stack.push(root.clone());
        on_stack.insert(root.clone(), true);

        let mut call_stack: Vec<Frame> = vec![Frame {
            node: root.clone(),
            next_child: 0,
        }];

        while let Some(frame) = call_stack.last_mut() {
            let v = frame.node.clone();
            let empty: Vec<String> = Vec::new();
            let children = adj.get(&v).unwrap_or(&empty);
            if frame.next_child < children.len() {
                let w = children[frame.next_child].clone();
                frame.next_child += 1;
                if !index_of.contains_key(&w) {
                    // recurse into w.
                    index_of.insert(w.clone(), next_index);
                    lowlink.insert(w.clone(), next_index);
                    next_index += 1;
                    stack.push(w.clone());
                    on_stack.insert(w.clone(), true);
                    call_stack.push(Frame {
                        node: w,
                        next_child: 0,
                    });
                } else if *on_stack.get(&w).unwrap_or(&false) {
                    // back-edge: update v's lowlink.
                    let w_idx = *index_of.get(&w).unwrap_or(&0);
                    let v_low = *lowlink.get(&v).unwrap_or(&0);
                    lowlink.insert(v.clone(), v_low.min(w_idx));
                }
            } else {
                // finished v. if v is a root of an SCC, pop one.
                let v_idx = *index_of.get(&v).unwrap_or(&0);
                let v_low = *lowlink.get(&v).unwrap_or(&0);
                if v_low == v_idx {
                    let mut component: Vec<String> = Vec::new();
                    // Tarjan invariant: v must be on the stack when we
                    // find it is an SCC root. `while let` terminates
                    // naturally on an empty stack (invariant violation)
                    // rather than looping forever.
                    while let Some(w) = stack.pop() {
                        on_stack.insert(w.clone(), false);
                        let is_v = w == v;
                        component.push(w);
                        if is_v {
                            break;
                        }
                    }
                    sccs.push(component);
                }
                call_stack.pop();
                // propagate lowlink to the parent (the new top of call_stack).
                if let Some(parent_frame) = call_stack.last() {
                    let p = parent_frame.node.clone();
                    let p_low = *lowlink.get(&p).unwrap_or(&0);
                    let v_low = *lowlink.get(&v).unwrap_or(&0);
                    lowlink.insert(p, p_low.min(v_low));
                }
            }
        }
    }
    sccs
}

// ---- second pass: bodies ---------------------------------------------------

impl<'src> Checker<'src> {
    fn check_item(&mut self, item: &ast::Item) -> TypedItem {
        let decl = |name: &String| self.types.get(name).map(|info| &info.decl);
        match item {
            ast::Item::Fn(d) => TypedItem::Fn(self.check_fn(d)),
            ast::Item::Struct(d) => TypedItem::Struct(TypedStructDecl {
                name: d.name.clone(),
                fields: match decl(&d.name) {
                    Some(TypeDecl::Struct(fields)) => fields
                        .iter()
                        .map(|(name, ty)| TypedField {
                            name: name.clone(),
                            ty: ty.clone(),
                        })
                        .collect(),
                    _ => Vec::new(),
                },
                span: d.span,
            }),
            ast::Item::Enum(d) => TypedItem::Enum(TypedEnumDecl {
                name: d.name.clone(),
                variants: match decl(&d.name) {
                    Some(TypeDecl::Enum(variants)) => variants
                        .iter()
                        .map(|(name, fields)| TypedVariant {
                            name: name.clone(),
                            fields: fields.clone(),
                        })
                        .collect(),
                    _ => Vec::new(),
                },
                span: d.span,
            }),
            ast::Item::Interface(d) => TypedItem::Interface(TypedInterfaceDecl {
                name: d.name.clone(),
                span: d.span,
            }),
        }
    }

    fn check_fn(&mut self, d: &ast::FnDecl) -> TypedFnDecl {
        let key = key_of(d);
        let mut typed = TypedFnDecl {
            type_name: d.type_name.clone(),
            name: d.name.clone(),
            params: Vec::new(),
            ret_ty: QalaType::Void,
            effect: EffectSet::pure(),
            body: TypedBlock {
                stmts: Vec::new(),
                value: None,
                ty: QalaType::Void,
                span: d.body.span,
            },
            span: d.span,
        };
        // a second function with the same name has had its error already.
        let Some(signature) = self.fns.get(&key).filter(|s| s.span == d.span).cloned() else {
            return typed;
        };
        let mut scope: HashMap<String, Local> = HashMap::new();
        let mut params = signature.params.iter();
        for p in &d.params {
            let ty = match (&d.type_name, p.is_self) {
                (Some(ty), true) => QalaType::Named(Symbol(ty.clone())),
                (None, true) => QalaType::Unknown,
                (_, false) => params.next().map_or(QalaType::Unknown, |p| p.ty.clone()),
            };
            if let Some(default) = &p.default
                && is_literal(default)
            {
                self.check_expr(default, &ty);
            }
            let local = Local {
                ty: ty.clone(),
                span: p.span,
                used: false,
                may_be_unused: true,
            };
            if scope.insert(p.name.clone(), local).is_some() {
                self.type_error(p.span, format!("duplicate parameter `{}`", p.name));
            }
            typed.params.push(TypedParam {
                is_self: p.is_self,
                name: p.name.clone(),
                ty,
                span: p.span,
            });
        }
        typed.ret_ty = signature.returns.clone();
        self.returns = signature.returns.clone();
        self.scopes = vec![scope];
        typed.body = self.check_block(&d.body, Some(&signature.returns));
        self.scopes.clear();
        self.check_unmatched_defer(&d.body);
        // the body may also end in a `return`, or never end.
        if typed.body.value.is_none()
            && typed.body.ty == QalaType::Void
            && !matches!(signature.returns, QalaType::Void | QalaType::Unknown)
        {
            self.errors.push(QalaError::MissingReturn {
                span: Span::new(d.body.span.end().saturating_sub(1), 1),
                fn_name: d.name.clone(),
                expected: signature.returns.display(),
            });
        }
        self.bodies.push(Body {
            key,
            span: d.span,
            says: signature.says,
            calls: std::mem::take(&mut self.calls),
        });
        typed
    }

    fn pop_scope(&mut self) {
        for (name, local) in self.scopes.pop().unwrap_or_default() {
            if !local.may_be_unused && !local.used && !name.starts_with('_') {
                self.warn(
                    "unused_var",
                    format!("unused variable `{name}`"),
                    local.span,
                    None,
                );
            }
        }
    }

    /// check a block. with a `want`, its value is checked against that type.
    fn check_block(&mut self, block: &ast::Block, want: Option<&QalaType>) -> TypedBlock {
        self.scopes.push(HashMap::new());
        let mut stmts = Vec::with_capacity(block.stmts.len());
        let mut left = false;
        let mut warned = false;
        let unreachable = |c: &mut Self, span: Span| {
            c.warn(
                "unreachable_code",
                "unreachable statement after `return`, `break`, or `continue`".to_string(),
                span,
                None,
            );
        };
        for stmt in &block.stmts {
            if left && !warned {
                unreachable(self, stmt.span());
                warned = true;
            }
            let (typed, leaves) = self.check_stmt(stmt);
            stmts.push(typed);
            left |= leaves;
        }
        let value = block.value.as_ref().map(|value| {
            if left && !warned {
                unreachable(self, value.span());
            }
            Box::new(match want {
                Some(want) => self.check_expr(value, want),
                None => self.infer(value, None),
            })
        });
        self.pop_scope();
        let ty = match (&value, want) {
            _ if left => QalaType::Never,
            (Some(value), _) if *value.ty() == QalaType::Never => QalaType::Never,
            // the value has been checked against it, so this is what it is now.
            (Some(_), Some(want)) => want.clone(),
            (Some(value), None) => value.ty().clone(),
            (None, _) => QalaType::Void,
        };
        TypedBlock {
            stmts,
            value,
            ty,
            span: block.span,
        }
    }

    /// check a statement, and say whether control always leaves the block at it.
    fn check_stmt(&mut self, stmt: &Stmt) -> (TypedStmt, bool) {
        match stmt {
            Stmt::Let {
                name,
                ty,
                init,
                span,
                ..
            } => {
                let (init, bound) = match ty {
                    Some(annotation) => {
                        let want = self.resolve_type(annotation);
                        let guided = std::mem::replace(&mut self.guided, false);
                        let init = self.check_expr(init, &want);
                        if !self.guided && *init.ty() == want && want != QalaType::Unknown {
                            self.warn(
                                "redundant_annotation",
                                format!(
                                    "redundant type annotation: `{want}` matches the inferred type"
                                ),
                                annotation.span(),
                                None,
                            );
                        }
                        self.guided |= guided;
                        (init, want)
                    }
                    None => {
                        let init = self.infer(init, None);
                        let ty = init.ty().clone();
                        (init, ty)
                    }
                };
                let leaves = *init.ty() == QalaType::Never;
                self.warn_if_shadowed(name, *span);
                if let Some(scope) = self.scopes.last_mut() {
                    scope.insert(
                        name.clone(),
                        Local {
                            ty: bound.clone(),
                            span: *span,
                            used: false,
                            may_be_unused: false,
                        },
                    );
                }
                let typed = TypedStmt::Let {
                    name: name.clone(),
                    ty: bound,
                    init,
                    span: *span,
                };
                (typed, leaves)
            }
            Stmt::If {
                cond,
                then_block,
                else_branch,
                span,
            } => {
                let cond = self.check_expr(cond, &QalaType::Bool);
                let then_block = self.check_block(then_block, None);
                let (else_branch, else_leaves) = match else_branch {
                    Some(ast::ElseBranch::Block(block)) => {
                        let block = self.check_block(block, None);
                        let leaves = block.ty == QalaType::Never;
                        (Some(TypedElseBranch::Block(block)), leaves)
                    }
                    Some(ast::ElseBranch::If(stmt)) => {
                        let (stmt, leaves) = self.check_stmt(stmt);
                        (Some(TypedElseBranch::If(Box::new(stmt))), leaves)
                    }
                    None => (None, false),
                };
                let leaves = then_block.ty == QalaType::Never && else_leaves;
                let typed = TypedStmt::If {
                    cond,
                    then_block,
                    else_branch,
                    span: *span,
                };
                (typed, leaves)
            }
            Stmt::While { cond, body, span } => {
                let cond = self.check_expr(cond, &QalaType::Bool);
                self.loops.push(false);
                let body = self.check_block(body, None);
                let has_break = self.loops.pop() == Some(true);
                let forever = matches!(cond, TypedExpr::Bool { value: true, .. });
                let typed = TypedStmt::While {
                    cond,
                    body,
                    span: *span,
                };
                (typed, forever && !has_break)
            }
            Stmt::For {
                var,
                iter,
                body,
                span,
            } => {
                let iter = self.infer(iter, None);
                let var_ty = match iter.ty() {
                    QalaType::Array(elem, _) => (**elem).clone(),
                    QalaType::Unknown => QalaType::Unknown,
                    _ => {
                        self.type_error(iter.span(), "for loop expects an array or range");
                        QalaType::Unknown
                    }
                };
                self.scopes.push(HashMap::from([(
                    var.clone(),
                    Local {
                        ty: var_ty.clone(),
                        span: *span,
                        used: false,
                        may_be_unused: true,
                    },
                )]));
                self.loops.push(false);
                let body = self.check_block(body, None);
                self.loops.pop();
                self.pop_scope();
                let typed = TypedStmt::For {
                    var: var.clone(),
                    var_ty,
                    iter,
                    body,
                    span: *span,
                };
                (typed, false)
            }
            Stmt::Return { value, span } => {
                self.can_leave("return", *span);
                let returns = self.returns.clone();
                let value = value.as_ref().map(|v| self.check_expr(v, &returns));
                if value.is_none() && !matches!(returns, QalaType::Void | QalaType::Unknown) {
                    self.mismatch(*span, returns.display(), &QalaType::Void);
                }
                (TypedStmt::Return { value, span: *span }, true)
            }
            Stmt::Break { span } => {
                match self.loops.last_mut() {
                    Some(has_break) => *has_break = true,
                    None => self.no_loop("break", *span),
                }
                (TypedStmt::Break { span: *span }, true)
            }
            Stmt::Continue { span } => {
                if self.loops.is_empty() {
                    self.no_loop("continue", *span);
                }
                (TypedStmt::Continue { span: *span }, true)
            }
            Stmt::Defer { expr, span } => {
                let place = std::mem::replace(&mut self.place, Place::Defer);
                let loops = std::mem::take(&mut self.loops);
                let expr = self.infer(expr, None);
                self.place = place;
                self.loops = loops;
                (TypedStmt::Defer { expr, span: *span }, false)
            }
            Stmt::Expr { expr, span } => {
                let expr = self.infer(expr, None);
                let leaves = *expr.ty() == QalaType::Never;
                (TypedStmt::Expr { expr, span: *span }, leaves)
            }
        }
    }

    /// `return` and `?` leave a function. a `defer` runs when it is already
    /// leaving, and a `comptime` runs when there is no function yet.
    fn can_leave(&mut self, what: &str, span: Span) {
        let place = match self.place {
            Place::Body => return,
            Place::Defer => "a deferred expression",
            Place::Comptime => "`comptime`",
        };
        self.type_error(span, format!("`{what}` can't be used inside {place}"));
    }

    /// a loop around the `defer` or the `comptime` doesn't count.
    fn no_loop(&mut self, what: &str, span: Span) {
        if self.place == Place::Body {
            self.type_error(span, format!("`{what}` only works inside a loop"));
        } else {
            self.can_leave(what, span);
        }
    }

    fn warn_if_shadowed(&mut self, name: &str, span: Span) {
        let outer = self.scopes.len().saturating_sub(1);
        let Some(prior) = self.scopes[..outer]
            .iter()
            .find_map(|scope| scope.get(name))
        else {
            return;
        };
        let (line, column) = self.lines.location(self.src, prior.span.start as usize);
        self.warn(
            "shadowed_var",
            format!("`{name}` shadows a binding from an outer scope"),
            span,
            Some(format!("the prior binding is at line {line}:{column}")),
        );
    }

    /// warn about a `let f = open(...)` with no `defer close(f)` in the same
    /// block. a file that the block hands on is somebody else's to close.
    fn check_unmatched_defer(&mut self, block: &ast::Block) {
        let is_name = |e: &Expr, name: &str| matches!(e, Expr::Ident { name: n, .. } if n == name);
        for stmt in &block.stmts {
            if let Stmt::Let {
                name, init, span, ..
            } = stmt
                && let Expr::Call { callee, .. } = init
                && is_name(callee, "open")
            {
                let handled = block.stmts.iter().any(|stmt| match stmt {
                    Stmt::Defer { expr, .. } => match expr {
                        Expr::Call { callee, args, .. } => {
                            is_name(callee, "close") && args.iter().any(|a| is_name(a, name))
                        }
                        Expr::MethodCall {
                            receiver,
                            name: method,
                            ..
                        } => method == "close" && is_name(receiver, name),
                        _ => false,
                    },
                    Stmt::Return { value: Some(v), .. } => is_name(v, name),
                    _ => false,
                }) || block.value.as_ref().is_some_and(|v| is_name(v, name));
                if !handled {
                    self.warn(
                        "unmatched_defer",
                        format!("resource `{name}` is acquired without a matching `defer close`"),
                        *span,
                        None,
                    );
                }
            }
            self.check_unmatched_defer_in(stmt);
        }
        if let Some(value) = &block.value
            && let Expr::Block { block, .. } = value.as_ref()
        {
            self.check_unmatched_defer(block);
        }
    }

    fn check_unmatched_defer_in(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::If {
                then_block,
                else_branch,
                ..
            } => {
                self.check_unmatched_defer(then_block);
                match else_branch {
                    Some(ast::ElseBranch::Block(block)) => self.check_unmatched_defer(block),
                    Some(ast::ElseBranch::If(stmt)) => self.check_unmatched_defer_in(stmt),
                    None => {}
                }
            }
            Stmt::While { body, .. } | Stmt::For { body, .. } => self.check_unmatched_defer(body),
            _ => {}
        }
    }
}

// ---- expressions -----------------------------------------------------------

impl<'src> Checker<'src> {
    /// check an expression that has to have a type.
    fn check_expr(&mut self, expr: &Expr, want: &QalaType) -> TypedExpr {
        let typed = self.infer(expr, Some(want));
        if typed.ty() != want {
            self.guided = true;
        }
        self.require(typed.ty(), want, typed.span());
        typed
    }

    /// give an expression a type. a `want` is what the caller will check the
    /// result against. it tells a `None` what it would hold, and things made of
    /// other values, like an array or a `match`, check each part against it.
    fn infer(&mut self, expr: &Expr, want: Option<&QalaType>) -> TypedExpr {
        self.depth += 1;
        let typed = if self.depth > MAX_DEPTH {
            self.type_error(expr.span(), "expression nests too deeply");
            TypedExpr::Int {
                value: 0,
                ty: QalaType::Unknown,
                span: expr.span(),
            }
        } else {
            self.infer_inner(expr, want)
        };
        self.depth -= 1;
        typed
    }

    fn infer_inner(&mut self, expr: &Expr, want: Option<&QalaType>) -> TypedExpr {
        match expr {
            Expr::Int { value, span } => TypedExpr::Int {
                value: *value,
                ty: QalaType::I64,
                span: *span,
            },
            Expr::Float { value, span } => TypedExpr::Float {
                value: *value,
                ty: QalaType::F64,
                span: *span,
            },
            Expr::Byte { value, span } => TypedExpr::Byte {
                value: *value,
                ty: QalaType::Byte,
                span: *span,
            },
            Expr::Str { value, span } => TypedExpr::Str {
                value: value.clone(),
                ty: QalaType::Str,
                span: *span,
            },
            Expr::Bool { value, span } => TypedExpr::Bool {
                value: *value,
                ty: QalaType::Bool,
                span: *span,
            },
            Expr::Ident { name, span } => self.infer_name(name, want, *span),
            Expr::Paren { inner, span } => {
                let inner = Box::new(self.infer(inner, want));
                TypedExpr::Paren {
                    ty: inner.ty().clone(),
                    inner,
                    span: *span,
                }
            }
            Expr::Tuple { elems, span } => {
                let wants = match want {
                    Some(QalaType::Tuple(wants)) if wants.len() == elems.len() => Some(wants),
                    _ => None,
                };
                let elems: Vec<_> = elems
                    .iter()
                    .enumerate()
                    .map(|(i, e)| match wants {
                        Some(wants) => self.check_expr(e, &wants[i]),
                        None => self.infer(e, None),
                    })
                    .collect();
                let ty = match (wants, want) {
                    (Some(_), Some(want)) => want.clone(),
                    _ => QalaType::Tuple(elems.iter().map(|e| e.ty().clone()).collect()),
                };
                TypedExpr::Tuple {
                    elems,
                    ty,
                    span: *span,
                }
            }
            Expr::ArrayLit { elems, span } => self.infer_array(elems, want, *span),
            Expr::ArrayRepeat { value, count, span } => {
                let (elem, len) = match want {
                    Some(QalaType::Array(elem, len)) => (Some(&**elem), *len),
                    _ => (None, None),
                };
                let value = match elem {
                    Some(elem) => self.check_expr(value, elem),
                    None => self.infer(value, None),
                };
                let count = self.check_expr(count, &QalaType::I64);
                let elem = elem.unwrap_or(value.ty()).clone();
                let len = match (len, &count) {
                    (Some(_), TypedExpr::Int { value, .. }) => usize::try_from(*value).ok(),
                    _ => None,
                };
                self.guided |= len.is_some();
                TypedExpr::ArrayRepeat {
                    value: Box::new(value),
                    count: Box::new(count),
                    ty: QalaType::Array(Box::new(elem), len),
                    span: *span,
                }
            }
            Expr::StructLit { name, fields, span } => self.infer_struct(name, fields, *span),
            Expr::FieldAccess { obj, name, span } => {
                if let Some(of) = self.type_named(obj)
                    && let Some(TypeDecl::Enum(_)) = self.decl(&of)
                {
                    return self.construct(&of, name, &[], *span);
                }
                let obj = self.infer(obj, None);
                let ty = match self.field(obj.ty(), name) {
                    Some(ty) => ty,
                    None => {
                        self.no_such("field", name, obj.ty(), *span);
                        QalaType::Unknown
                    }
                };
                TypedExpr::FieldAccess {
                    obj: Box::new(obj),
                    name: name.clone(),
                    ty,
                    span: *span,
                }
            }
            Expr::MethodCall {
                receiver,
                name,
                args,
                span,
            } => {
                let args: Vec<&Expr> = args.iter().collect();
                self.check_method_call(receiver, name, &args, *span)
            }
            Expr::Call { callee, args, span } => {
                let args: Vec<&Expr> = args.iter().collect();
                self.check_call(callee, &args, want, *span)
            }
            Expr::Pipeline { lhs, call, span } => {
                // `x |> f(a)` is `f(x, a)`.
                let mut all: Vec<&Expr> = vec![lhs];
                match &**call {
                    Expr::Call { callee, args, .. } => {
                        all.extend(args);
                        self.check_call(callee, &all, want, *span)
                    }
                    Expr::MethodCall {
                        receiver,
                        name,
                        args,
                        ..
                    } => {
                        all.extend(args);
                        self.check_method_call(receiver, name, &all, *span)
                    }
                    callee => self.check_call(callee, &all, want, *span),
                }
            }
            Expr::Index { obj, index, span } => {
                let obj = self.infer(obj, None);
                let index = self.check_expr(index, &QalaType::I64);
                let ty = match obj.ty() {
                    QalaType::Array(elem, _) => (**elem).clone(),
                    QalaType::Unknown => QalaType::Unknown,
                    other => {
                        let message = format!("cannot index `{other}`");
                        self.type_error(*span, message);
                        QalaType::Unknown
                    }
                };
                TypedExpr::Index {
                    obj: Box::new(obj),
                    index: Box::new(index),
                    ty,
                    span: *span,
                }
            }
            Expr::Try { expr, span } => self.infer_try(expr, *span),
            Expr::Unary { op, operand, span } => {
                let (operand, ty) = match op {
                    UnaryOp::Not => (self.check_expr(operand, &QalaType::Bool), QalaType::Bool),
                    UnaryOp::Neg => {
                        let operand = self.infer(operand, None);
                        let ty = match operand.ty() {
                            ty @ (QalaType::I64 | QalaType::F64 | QalaType::Never) => ty.clone(),
                            other => {
                                let other = other.clone();
                                self.mismatch(operand.span(), "i64 or f64", &other);
                                QalaType::Unknown
                            }
                        };
                        (operand, ty)
                    }
                };
                TypedExpr::Unary {
                    op: op.clone(),
                    operand: Box::new(operand),
                    ty,
                    span: *span,
                }
            }
            Expr::Binary { op, lhs, rhs, span } => self.infer_binary(op, lhs, rhs, *span),
            Expr::Range {
                start,
                end,
                inclusive,
                span,
            } => {
                let mut bound = |e: &Option<Box<Expr>>| match e {
                    Some(e) => self.check_expr(e, &QalaType::I64),
                    None => {
                        self.type_error(*span, "a range needs a start and an end");
                        TypedExpr::Int {
                            value: 0,
                            ty: QalaType::Unknown,
                            span: *span,
                        }
                    }
                };
                TypedExpr::Range {
                    start: Box::new(bound(start)),
                    end: Box::new(bound(end)),
                    inclusive: *inclusive,
                    ty: QalaType::Array(Box::new(QalaType::I64), None),
                    span: *span,
                }
            }
            Expr::Comptime { body, span } => {
                // it runs before the program does: no locals, no function to
                // return from, and its calls are the compiler's to make.
                let calls = std::mem::take(&mut self.calls);
                let loops = std::mem::take(&mut self.loops);
                let scopes = std::mem::take(&mut self.scopes);
                let hidden = std::mem::replace(&mut self.out_of_reach, scopes);
                let place = std::mem::replace(&mut self.place, Place::Comptime);
                let body = self.infer(body, want);
                self.place = place;
                self.scopes = std::mem::replace(&mut self.out_of_reach, hidden);
                self.loops = loops;
                let made = std::mem::replace(&mut self.calls, calls);
                self.at_compile_time.extend(made);
                use QalaType::*;
                if !matches!(body.ty(), I64 | F64 | Bool | Byte | Str | Void | Unknown) {
                    self.errors.push(QalaError::ComptimeResultNotConstable {
                        span: *span,
                        type_name: body.ty().display(),
                    });
                }
                TypedExpr::Comptime {
                    ty: body.ty().clone(),
                    body: Box::new(body),
                    span: *span,
                }
            }
            Expr::Block { block, span } => {
                let block = self.check_block(block, want);
                TypedExpr::Block {
                    ty: block.ty.clone(),
                    block,
                    span: *span,
                }
            }
            Expr::Match {
                scrutinee,
                arms,
                span,
            } => self.check_match(scrutinee, arms, want, *span),
            Expr::OrElse {
                expr,
                fallback,
                span,
            } => {
                let expr = self.infer(expr, None);
                let success = match expr.ty() {
                    QalaType::Result(held, _) | QalaType::Option(held) => (**held).clone(),
                    QalaType::Unknown => QalaType::Unknown,
                    other => {
                        let message =
                            format!("`or` left operand must be Result or Option, found `{other}`");
                        self.type_error(expr.span(), message);
                        QalaType::Unknown
                    }
                };
                let (fallback, ty) = match want {
                    Some(want) => {
                        self.require(&success, want, expr.span());
                        (self.check_expr(fallback, want), want.clone())
                    }
                    None => {
                        let fallback = self.infer(fallback, None);
                        let ty = self.merge(Some(success), fallback.ty(), fallback.span());
                        (fallback, ty)
                    }
                };
                TypedExpr::OrElse {
                    expr: Box::new(expr),
                    fallback: Box::new(fallback),
                    ty,
                    span: *span,
                }
            }
            Expr::Interpolation { parts, span } => TypedExpr::Interpolation {
                parts: parts
                    .iter()
                    .map(|p| match p {
                        ast::InterpPart::Literal(s) => TypedInterpPart::Literal(s.clone()),
                        ast::InterpPart::Expr(e) => TypedInterpPart::Expr(self.infer(e, None)),
                    })
                    .collect(),
                ty: QalaType::Str,
                span: *span,
            },
        }
    }

    // ---- names -------------------------------------------------------------

    /// a name by itself. a local wins over a function, the program's functions
    /// win over the built-in ones, and variants come last.
    fn infer_name(&mut self, name: &str, want: Option<&QalaType>, span: Span) -> TypedExpr {
        if let Some(ty) = self.local(name) {
            return TypedExpr::Local {
                name: name.to_string(),
                ty,
                span,
            };
        }
        let key = free(name);
        if let Some(signature) = self.fns.get(&key) {
            let ty = QalaType::Function {
                params: signature.params.iter().map(|p| p.ty.clone()).collect(),
                returns: Box::new(signature.returns.clone()),
                effect: Latent::function(key.clone()),
            };
            return TypedExpr::Function { key, ty, span };
        }
        if let Some((_, builtin)) = stdlib::find(name) {
            let ty = match fixed_types(name) {
                Some((params, returns)) => QalaType::Function {
                    params,
                    returns: Box::new(returns),
                    effect: Latent::known(builtin.effect),
                },
                None => {
                    self.type_error(
                        span,
                        format!("`{name}` works on more than one type, so it can only be called. write a function that calls it, and use that"),
                    );
                    QalaType::Unknown
                }
            };
            return TypedExpr::Function { key, ty, span };
        }
        if is_builtin_variant(name) {
            return self.construct_builtin(name, &[], want, span);
        }
        if let Some(owner) = self.owner_of(name, want, span) {
            return self.construct(&owner, name, &[], span);
        }
        self.undefined(name, span);
        TypedExpr::Local {
            name: name.to_string(),
            ty: QalaType::Unknown,
            span,
        }
    }

    /// a local's type, if there is one with this name. it counts as used now.
    fn local(&mut self, name: &str) -> Option<QalaType> {
        self.scopes.iter_mut().rev().find_map(|scope| {
            scope.get_mut(name).map(|local| {
                local.used = true;
                local.ty.clone()
            })
        })
    }

    fn undefined(&mut self, name: &str, span: Span) {
        if self
            .out_of_reach
            .iter()
            .any(|scope| scope.contains_key(name))
        {
            self.type_error(
                span,
                format!(
                    "`{name}` only gets its value when the program runs, so `comptime` can't use it"
                ),
            );
        } else {
            self.errors.push(QalaError::UndefinedName {
                span,
                name: name.to_string(),
            });
        }
    }

    fn decl(&self, name: &str) -> Option<&TypeDecl> {
        self.types.get(name).map(|info| &info.decl)
    }

    /// `Shape` in `Shape.Circle(1.0)`: a type's name where a value could be.
    fn type_named(&self, expr: &Expr) -> Option<String> {
        match expr {
            Expr::Ident { name, .. }
                if self.types.contains_key(name)
                    && !self.scopes.iter().any(|scope| scope.contains_key(name)) =>
            {
                Some(name.clone())
            }
            _ => None,
        }
    }

    /// the enums with a variant of this name, in alphabetical order.
    fn enums_with(&self, variant: &str) -> Vec<String> {
        self.types
            .iter()
            .filter(|(_, info)| match &info.decl {
                TypeDecl::Enum(variants) => variants.iter().any(|(name, _)| name == variant),
                _ => false,
            })
            .map(|(name, _)| name.clone())
            .collect()
    }

    /// the enum a bare variant name belongs to. when two enums share the name,
    /// the wanted type decides, and without one it's an error.
    fn owner_of(&mut self, variant: &str, want: Option<&QalaType>, span: Span) -> Option<String> {
        let owners = self.enums_with(variant);
        if owners.len() < 2 {
            return owners.into_iter().next();
        }
        if let Some(QalaType::Named(Symbol(wanted))) = want
            && owners.contains(wanted)
        {
            self.guided = true;
            return Some(wanted.clone());
        }
        let first = owners[0].clone();
        self.type_error(
            span,
            format!(
                "`{variant}` is a variant of {}, so say which one: `{first}.{variant}`",
                owners
                    .iter()
                    .map(|owner| format!("`{owner}`"))
                    .collect::<Vec<_>>()
                    .join(" and of ")
            ),
        );
        Some(first)
    }

    fn field(&self, ty: &QalaType, field: &str) -> Option<QalaType> {
        match ty {
            QalaType::Named(Symbol(name)) => match self.decl(name) {
                Some(TypeDecl::Struct(fields)) => fields
                    .iter()
                    .find(|(name, _)| name == field)
                    .map(|(_, ty)| ty.clone()),
                _ => None,
            },
            QalaType::Tuple(elems) => elems.get(field.parse::<usize>().ok()?).cloned(),
            QalaType::Unknown => Some(QalaType::Unknown),
            _ => None,
        }
    }

    fn no_such(&mut self, what: &str, name: &str, ty: &QalaType, span: Span) {
        if *ty != QalaType::Unknown {
            self.type_error(span, format!("no {what} `{name}` on type `{ty}`"));
        }
    }

    // ---- values made of other values ---------------------------------------

    /// a user enum's variant with its values, if it has any.
    fn construct(&mut self, of: &str, name: &str, args: &[&Expr], span: Span) -> TypedExpr {
        let fields = match self.decl(of) {
            Some(TypeDecl::Enum(variants)) => variants
                .iter()
                .find(|(variant, _)| variant == name)
                .map(|(_, fields)| fields.clone()),
            _ => None,
        };
        let ty = QalaType::Named(Symbol(of.to_string()));
        let Some(fields) = fields else {
            self.type_error(span, format!("variant `{name}` is not part of enum `{of}`"));
            for arg in args {
                self.infer(arg, None);
            }
            return TypedExpr::Local {
                name: name.to_string(),
                ty: QalaType::Unknown,
                span,
            };
        };
        if args.len() != fields.len() {
            self.type_error(
                span,
                format!(
                    "variant `{name}` of `{of}` expects {}, found {}",
                    count(fields.len(), "argument"),
                    args.len()
                ),
            );
        }
        let args = args
            .iter()
            .enumerate()
            .map(|(i, arg)| match fields.get(i) {
                Some(ty) => self.check_expr(arg, ty),
                None => self.infer(arg, None),
            })
            .collect();
        TypedExpr::Variant {
            of: of.to_string(),
            name: name.to_string(),
            args,
            ty,
            span,
        }
    }

    /// `Some`, `None`, `Ok` and `Err`. the side that isn't there gets its type
    /// from what is wanted, or stays open.
    fn construct_builtin(
        &mut self,
        name: &str,
        args: &[&Expr],
        want: Option<&QalaType>,
        span: Span,
    ) -> TypedExpr {
        let of = if matches!(name, "Ok" | "Err") {
            "Result"
        } else {
            "Option"
        };
        let wanted = match (name, want) {
            ("Some" | "None", Some(QalaType::Option(held))) => Some(&**held),
            ("Ok", Some(QalaType::Result(held, _))) => Some(&**held),
            ("Err", Some(QalaType::Result(_, held))) => Some(&**held),
            _ => None,
        };
        let takes = usize::from(name != "None");
        if args.len() != takes {
            self.type_error(
                span,
                format!(
                    "`{name}` expects {}, found {}",
                    count(takes, "argument"),
                    args.len()
                ),
            );
        }
        let args: Vec<TypedExpr> = args
            .iter()
            .map(|arg| match wanted {
                Some(wanted) => self.check_expr(arg, wanted),
                None => self.infer(arg, None),
            })
            .collect();
        let ty = match (wanted, want) {
            (Some(_), Some(want)) => {
                self.guided = true;
                want.clone()
            }
            _ => {
                let held = args.first().map_or(QalaType::Never, |arg| arg.ty().clone());
                match name {
                    "Ok" => QalaType::Result(Box::new(held), Box::new(QalaType::Never)),
                    "Err" => QalaType::Result(Box::new(QalaType::Never), Box::new(held)),
                    _ => QalaType::Option(Box::new(held)),
                }
            }
        };
        TypedExpr::Variant {
            of: of.to_string(),
            name: name.to_string(),
            args,
            ty,
            span,
        }
    }

    /// an array literal is a `[T]`. it is a `[T; n]` where one is wanted.
    fn infer_array(&mut self, elems: &[Expr], want: Option<&QalaType>, span: Span) -> TypedExpr {
        let (elems, ty) = match want {
            Some(want @ QalaType::Array(elem, len)) => {
                self.guided |= len.is_some() || elems.is_empty();
                let found = elems.len();
                let elems: Vec<_> = elems.iter().map(|e| self.check_expr(e, elem)).collect();
                if len.is_some_and(|len| len != found) {
                    self.mismatch(
                        span,
                        want.display(),
                        &QalaType::Array(elem.clone(), Some(found)),
                    );
                }
                (elems, want.clone())
            }
            _ if elems.is_empty() => {
                self.type_error(
                    span,
                    "cannot infer element type of empty array. give it one: `let xs: [i64] = []`",
                );
                (Vec::new(), QalaType::Unknown)
            }
            _ => {
                let mut elem = None;
                let elems: Vec<_> = elems
                    .iter()
                    .map(|e| {
                        let e = self.infer(e, None);
                        elem = Some(self.merge(elem.take(), e.ty(), e.span()));
                        e
                    })
                    .collect();
                let elem = elem.unwrap_or(QalaType::Unknown);
                (elems, QalaType::Array(Box::new(elem), None))
            }
        };
        TypedExpr::ArrayLit { elems, ty, span }
    }

    fn infer_struct(&mut self, name: &str, fields: &[ast::FieldInit], span: Span) -> TypedExpr {
        let declared = match self.decl(name) {
            Some(TypeDecl::Struct(fields)) => fields.clone(),
            _ => {
                self.undefined(name, span);
                for field in fields {
                    self.infer(&field.value, None);
                }
                return TypedExpr::StructLit {
                    name: name.to_string(),
                    fields: Vec::new(),
                    ty: QalaType::Unknown,
                    span,
                };
            }
        };
        let missing: Vec<&str> = declared
            .iter()
            .filter(|(name, _)| !fields.iter().any(|f| f.name == *name))
            .map(|(name, _)| name.as_str())
            .collect();
        if !missing.is_empty() {
            let message = format!(
                "missing field(s) in struct literal `{name}`: {}",
                missing.join(", ")
            );
            self.type_error(span, message);
        }
        self.no_repeats("field", fields.iter().map(|f| (&f.name, f.span)));
        let fields = fields
            .iter()
            .map(|field| {
                let value = match declared.iter().find(|(name, _)| *name == field.name) {
                    Some((_, ty)) => self.check_expr(&field.value, ty),
                    None => {
                        self.type_error(
                            field.span,
                            format!("no field `{}` on struct `{name}`", field.name),
                        );
                        self.infer(&field.value, None)
                    }
                };
                TypedFieldInit {
                    name: field.name.clone(),
                    value,
                    span: field.span,
                }
            })
            .collect();
        TypedExpr::StructLit {
            name: name.to_string(),
            fields,
            ty: QalaType::Named(Symbol(name.to_string())),
            span,
        }
    }

    // ---- operators ---------------------------------------------------------

    /// `expr?`: the value inside, or leave the function with the failure. so
    /// the function has to be able to return that failure.
    fn infer_try(&mut self, expr: &Expr, span: Span) -> TypedExpr {
        self.can_leave("?", span);
        let expr = self.infer(expr, None);
        let returns = self.returns.clone();
        let ty = match (expr.ty(), &returns) {
            (QalaType::Unknown, _) => QalaType::Unknown,
            (QalaType::Option(held), QalaType::Option(_)) => (**held).clone(),
            (QalaType::Result(held, error), QalaType::Result(_, wanted)) => {
                let (held, error) = ((**held).clone(), (**error).clone());
                self.require(&error, wanted, span);
                held
            }
            (QalaType::Option(held) | QalaType::Result(held, _), _) => {
                let held = (**held).clone();
                if returns != QalaType::Unknown {
                    let message = match &returns {
                        QalaType::Option(_) | QalaType::Result(..) => format!(
                            "`?` on `{}` inside a function that returns `{returns}`",
                            expr.ty()
                        ),
                        _ => format!(
                            "`?` outside a Result-returning or Option-returning function (return type is `{returns}`); change the return type to `Result<_, _>` or `Option<_>`"
                        ),
                    };
                    self.errors
                        .push(QalaError::RedundantQuestionOperator { span, message });
                }
                held
            }
            (other, _) => {
                let message = format!("`?` operand must be Result or Option, found `{other}`");
                self.type_error(span, message);
                QalaType::Unknown
            }
        };
        TypedExpr::Try {
            expr: Box::new(expr),
            ty,
            span,
        }
    }

    fn infer_binary(&mut self, op: &BinOp, lhs: &Expr, rhs: &Expr, span: Span) -> TypedExpr {
        use QalaType::*;
        if matches!(op, BinOp::And | BinOp::Or) {
            return TypedExpr::Binary {
                op: op.clone(),
                lhs: Box::new(self.check_expr(lhs, &Bool)),
                rhs: Box::new(self.check_expr(rhs, &Bool)),
                ty: Bool,
                span,
            };
        }
        let lhs = self.infer(lhs, None);
        // the left side can tell the right which `Red` is meant.
        let hint = matches!(lhs.ty(), Named(_)).then(|| lhs.ty().clone());
        let rhs = self.infer(rhs, hint.as_ref());
        let shared = lhs.ty().join(rhs.ty());
        if shared.is_none() {
            self.mismatch(span, lhs.ty().display(), rhs.ty());
        }
        let shared = shared.unwrap_or(Unknown);
        let works = match op {
            BinOp::Add => matches!(shared, I64 | F64 | Str | Never | Unknown),
            BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem => {
                matches!(shared, I64 | F64 | Never | Unknown)
            }
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                matches!(shared, I64 | F64 | Byte | Str | Never | Unknown)
            }
            _ => true,
        };
        if !works {
            self.type_error(
                span,
                format!("`{}` doesn't work on `{shared}`", op.symbol()),
            );
        }
        let ty = match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem if works => shared,
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem => Unknown,
            _ => Bool,
        };
        TypedExpr::Binary {
            op: op.clone(),
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
            ty,
            span,
        }
    }
}

// ---- calls -----------------------------------------------------------------

impl<'src> Checker<'src> {
    /// write a call down for `effects.rs`.
    fn record(&mut self, name: String, span: Span, effect: Latent, unsaid: Option<String>) {
        self.calls.push(Call {
            name,
            span,
            effect,
            unsaid,
        });
    }

    fn check_call(
        &mut self,
        callee: &Expr,
        args: &[&Expr],
        want: Option<&QalaType>,
        span: Span,
    ) -> TypedExpr {
        if let Expr::Ident { name, span: at } = callee
            && !self.scopes.iter().any(|scope| scope.contains_key(name))
        {
            let key = free(name);
            if self.fns.contains_key(&key) {
                return on_line_of(*at, self.call_function(key, None, args, span));
            }
            if let Some((_, builtin)) = stdlib::find(name) {
                return on_line_of(*at, self.call_builtin(builtin, None, args, span));
            }
            if is_builtin_variant(name) {
                return self.construct_builtin(name, args, want, span);
            }
            if let Some(owner) = self.owner_of(name, want, *at) {
                return self.construct(&owner, name, args, span);
            }
        }
        // anything else has to be a value that is a function.
        let callee = self.infer(callee, None);
        self.call_value(callee, args, span)
    }

    fn call_function(
        &mut self,
        key: FnKey,
        receiver: Option<TypedExpr>,
        args: &[&Expr],
        span: Span,
    ) -> TypedExpr {
        let signature = self.fns[&key].clone();
        self.record(key.to_string(), span, Latent::function(key.clone()), None);
        let mut typed = self.check_args(&key.to_string(), &signature.params, args, span);
        if let Some(receiver) = receiver {
            typed.insert(0, receiver);
        }
        direct_call(key, typed, signature.returns, span)
    }

    fn check_args(
        &mut self,
        name: &str,
        params: &[Param],
        args: &[&Expr],
        span: Span,
    ) -> Vec<TypedExpr> {
        let mut typed: Vec<TypedExpr> = args
            .iter()
            .enumerate()
            .map(|(i, arg)| match params.get(i) {
                Some(param) => self.check_expr(arg, &param.ty),
                None => self.infer(arg, None),
            })
            .collect();
        // a mistake in the default itself is reported where it is written.
        let defaults = params
            .iter()
            .skip(args.len())
            .map_while(|p| p.default.as_ref());
        typed.extend(
            defaults
                .map(|default| self.infer(default, None))
                .collect::<Vec<_>>(),
        );
        self.check_count(name, params.len(), typed.len(), args.len(), span);
        typed
    }

    fn check_count(&mut self, name: &str, wants: usize, has: usize, given: usize, span: Span) {
        if wants != has {
            self.type_error(
                span,
                format!(
                    "function `{name}` expects {}, found {given}",
                    count(wants, "argument")
                ),
            );
        }
        // one byte of bytecode counts the arguments, and `self` is one of them.
        if has > 254 {
            self.type_error(span, "a call can pass at most 254 arguments");
        }
    }

    /// call whatever function a value holds.
    fn call_value(&mut self, callee: TypedExpr, args: &[&Expr], span: Span) -> TypedExpr {
        let ty = callee.ty().clone();
        let (args, returns) = match &ty {
            QalaType::Function {
                params,
                returns,
                effect,
            } => {
                let name = self.name_of(callee.span());
                let unsaid = effect.known.is_none().then(|| ty.display());
                self.record(name.clone(), span, effect.clone(), unsaid);
                let params: Vec<Param> = params
                    .iter()
                    .map(|ty| Param {
                        ty: ty.clone(),
                        default: None,
                    })
                    .collect();
                let args = self.check_args(&name, &params, args, span);
                (args, (**returns).clone())
            }
            _ => {
                // an `Unknown` had its error already. if it somehow hasn't,
                // nobody knows what this call does, and it can't pass.
                if ty != QalaType::Unknown || self.errors.is_empty() {
                    self.type_error(span, format!("cannot call value of type `{ty}`"));
                }
                let args = args.iter().map(|arg| self.infer(arg, None)).collect();
                (args, QalaType::Unknown)
            }
        };
        TypedExpr::Call {
            callee: Box::new(callee),
            args,
            ty: returns,
            span,
        }
    }

    /// what the source calls something, for a message: its text, if it's short.
    fn name_of(&self, span: Span) -> String {
        let text = span.slice(self.src);
        if text.contains('\n') || text.chars().count() > 40 {
            return "this function".to_string();
        }
        text.to_string()
    }

    fn check_method_call(
        &mut self,
        receiver: &Expr,
        name: &str,
        args: &[&Expr],
        span: Span,
    ) -> TypedExpr {
        // `Config.default()` and `Shape.Circle(1.0)` name a type, not a value.
        if let Some(of) = self.type_named(receiver) {
            let key = FnKey {
                type_name: Some(of.clone()),
                name: name.to_string(),
            };
            match self.fns.get(&key).map(|s| s.takes_self) {
                Some(false) => return self.call_function(key, None, args, span),
                Some(true) => self.type_error(
                    span,
                    format!("`{key}` works on a `{of}`, so call it on one: `value.{name}(...)`"),
                ),
                None if matches!(self.decl(&of), Some(TypeDecl::Enum(_))) => {
                    return self.construct(&of, name, args, span);
                }
                None => self.type_error(span, format!("no function `{name}` on type `{of}`")),
            }
            return self.poisoned_call(args, span);
        }

        let receiver = self.infer(receiver, None);
        let ty = receiver.ty().clone();
        if let QalaType::Named(Symbol(of)) = &ty {
            let key = FnKey {
                type_name: Some(of.clone()),
                name: name.to_string(),
            };
            match self.fns.get(&key).map(|s| s.takes_self) {
                Some(true) => return self.call_function(key, Some(receiver), args, span),
                Some(false) => {
                    self.type_error(
                        span,
                        format!(
                            "`{key}` doesn't take `self`, so call it on the type: `{key}(...)`"
                        ),
                    );
                }
                None => {
                    if let Some(TypeDecl::Interface(methods)) = self.decl(of)
                        && let Some(method) = methods.iter().find(|m| m.name == name)
                    {
                        let returns = method.returns.clone();
                        let effect = method.says.map_or(Latent::unsaid(), Latent::known);
                        let unsaid = method.says.is_none().then(|| method.display());
                        let params: Vec<Param> = method
                            .params
                            .iter()
                            .map(|ty| Param {
                                ty: ty.clone(),
                                default: None,
                            })
                            .collect();
                        self.record(key.to_string(), span, effect, unsaid);
                        let args = self.check_args(&key.to_string(), &params, args, span);
                        return TypedExpr::MethodCall {
                            receiver: Box::new(receiver),
                            name: name.to_string(),
                            args,
                            ty: returns,
                            span,
                        };
                    }
                    // a field that holds a function.
                    if let Some(field) = self.field(&ty, name) {
                        // `h.run` in `h.run(5)`.
                        let at = receiver.span();
                        let dot = self.src.get(at.end()..).and_then(|rest| rest.find(name));
                        let len = at.len as usize + dot.unwrap_or(0) + name.len();
                        let callee = TypedExpr::FieldAccess {
                            span: Span::new(at.start as usize, len),
                            obj: Box::new(receiver),
                            name: name.to_string(),
                            ty: field,
                        };
                        return self.call_value(callee, args, span);
                    }
                    self.no_such("method", name, &ty, span);
                }
            }
        } else if ty == QalaType::FileHandle
            && let Some((_, builtin)) = match name {
                "read_all" => stdlib::find("FileHandle.read_all"),
                "close" => stdlib::find("close"),
                _ => None,
            }
        {
            return self.call_builtin(builtin, Some(receiver), args, span);
        } else {
            self.no_such("method", name, &ty, span);
        }
        for arg in args {
            self.infer(arg, None);
        }
        TypedExpr::MethodCall {
            receiver: Box::new(receiver),
            name: name.to_string(),
            args: Vec::new(),
            ty: QalaType::Unknown,
            span,
        }
    }

    /// a call that has had its error. the arguments are still checked.
    fn poisoned_call(&mut self, args: &[&Expr], span: Span) -> TypedExpr {
        for arg in args {
            self.infer(arg, None);
        }
        TypedExpr::Local {
            name: String::new(),
            ty: QalaType::Unknown,
            span,
        }
    }

    /// a call to a built-in. half of them work on more than one type, so those
    /// are checked by hand.
    fn call_builtin(
        &mut self,
        builtin: &'static Builtin,
        receiver: Option<TypedExpr>,
        args: &[&Expr],
        span: Span,
    ) -> TypedExpr {
        use QalaType::*;
        let name = builtin.name;
        self.record(name.to_string(), span, Latent::known(builtin.effect), None);
        let key = match name.split_once('.') {
            Some((of, method)) => FnKey {
                type_name: Some(of.to_string()),
                name: method.to_string(),
            },
            None => free(name),
        };
        if let Some(receiver) = receiver {
            self.check_count(name, 0, args.len(), args.len(), span);
            let returns = match name {
                "close" => Void,
                _ => Result(Box::new(Str), Box::new(Str)),
            };
            return direct_call(key, vec![receiver], returns, span);
        }
        let wants = match name {
            "reduce" => 3,
            "push" | "map" | "filter" => 2,
            _ => 1,
        };
        if args.len() != wants {
            self.check_count(name, wants, args.len(), args.len(), span);
            let args = args.iter().map(|arg| self.infer(arg, None)).collect();
            return direct_call(key, args, Unknown, span);
        }
        if let Some((params, returns)) = fixed_types(name) {
            let args = args
                .iter()
                .zip(&params)
                .map(|(arg, ty)| self.check_expr(arg, ty))
                .collect();
            return direct_call(key, args, returns, span);
        }
        let first = self.infer(args[0], None);
        let of = first.ty().clone();
        let at = first.span();
        let (args, returns) = match name {
            "type_of" => (vec![first], Str),
            "len" => {
                if !matches!(of, Array(..) | Str | Never | Unknown) {
                    self.type_error(
                        at,
                        format!("`len` takes an array or a string, found `{of}`"),
                    );
                }
                (vec![first], I64)
            }
            "abs" => {
                if !matches!(of, I64 | F64 | Never) {
                    self.mismatch(at, "i64 or f64", &of);
                }
                let returns = if matches!(of, I64 | F64) { of } else { Unknown };
                (vec![first], returns)
            }
            "push" => {
                let elem = self.growable(name, &of, at);
                let value = match elem {
                    Unknown => self.infer(args[1], None),
                    elem => self.check_expr(args[1], &elem),
                };
                (vec![first, value], Void)
            }
            "pop" => {
                let elem = self.growable(name, &of, at);
                (vec![first], Option(Box::new(elem)))
            }
            "map" => {
                let elem = self.element(name, &of, at);
                let (f, returns) = self.check_callback(args[1], &[elem], None);
                (vec![first, f], Array(Box::new(returns), None))
            }
            "filter" => {
                let elem = self.element(name, &of, at);
                let (f, _) = self.check_callback(args[1], std::slice::from_ref(&elem), Some(&Bool));
                (vec![first, f], Array(Box::new(elem), None))
            }
            _ => {
                // the callback takes the running value back, so its result has
                // to fit where the starting value went.
                let elem = self.element(name, &of, at);
                let start = self.infer(args[1], None);
                let given = [start.ty().clone(), elem];
                let (f, returns) = self.check_callback(args[2], &given, None);
                if let Function { params, .. } = f.ty()
                    && let Some(takes) = params.first().cloned()
                    && returns != Unknown
                {
                    let before = self.flows.len();
                    self.require(&returns, &takes, f.span());
                    self.are_arguments(before);
                }
                let ty = self.merge(Some(given[0].clone()), &returns, f.span());
                (vec![first, start, f], ty)
            }
        };
        direct_call(key, args, returns, span)
    }

    /// what an array holds, for the built-ins that go through one.
    fn element(&mut self, name: &str, array: &QalaType, span: Span) -> QalaType {
        match array {
            QalaType::Array(elem, _) => (**elem).clone(),
            QalaType::Unknown => QalaType::Unknown,
            other => {
                self.type_error(
                    span,
                    format!("`{name}` takes an array first, found `{other}`"),
                );
                QalaType::Unknown
            }
        }
    }

    /// like [`element`](Self::element), for `push` and `pop`. an array with its
    /// length in its type has to keep it.
    fn growable(&mut self, name: &str, array: &QalaType, span: Span) -> QalaType {
        if let QalaType::Array(elem, Some(n)) = array {
            self.type_error(
                span,
                format!(
                    "`{name}` changes how long an array is, and a `{array}` always has {}. use a `[{elem}]`",
                    count(*n, "element")
                ),
            );
        }
        self.element(name, array, span)
    }

    /// the function `map`, `filter` or `reduce` calls, and what it returns. the
    /// call happens inside the built-in, so it is written down here.
    fn check_callback(
        &mut self,
        arg: &Expr,
        given: &[QalaType],
        returns: Option<&QalaType>,
    ) -> (TypedExpr, QalaType) {
        let f = self.infer(arg, None);
        let ty = f.ty().clone();
        let span = f.span();
        if ty == QalaType::Unknown {
            return (f, QalaType::Unknown);
        }
        let mut moves = Moves::default();
        if let QalaType::Function {
            params,
            returns: got,
            effect,
        } = &ty
            && params.len() == given.len()
            && given
                .iter()
                .zip(params)
                .all(|(g, p)| self.fits(g, p, &mut moves))
            && returns.is_none_or(|want| self.fits(got, want, &mut moves))
        {
            let before = self.flows.len();
            self.carry(moves, span);
            self.are_arguments(before);
            let unsaid = effect.known.is_none().then(|| ty.display());
            self.record(self.name_of(span), span, effect.clone(), unsaid);
            return (f, (**got).clone());
        }
        let given: Vec<String> = given.iter().map(QalaType::display).collect();
        let returns = returns.map_or("_".to_string(), QalaType::display);
        self.mismatch(span, format!("fn({}) -> {returns}", given.join(", ")), &ty);
        (f, QalaType::Unknown)
    }

    // ---- fitting one type into another -------------------------------------

    /// report it when a value of type `from` can't go where an `into` is wanted.
    fn require(&mut self, from: &QalaType, into: &QalaType, span: Span) {
        let mut moves = Moves::default();
        if self.fits(from, into, &mut moves) {
            self.carry(moves, span);
        } else if let Some(unmet) = moves.unmet {
            self.errors.push(QalaError::InterfaceNotSatisfied {
                span,
                ty: unmet.ty,
                interface: unmet.interface,
                missing: unmet.missing,
                mismatched: unmet.mismatched,
            });
        } else {
            self.mismatch(span, into.display(), from);
        }
    }

    /// remember the function values that moved. what they do isn't known until
    /// every body has been read.
    fn carry(&mut self, moves: Moves, span: Span) {
        for m in moves.values {
            if m.into.known.is_some() {
                self.flows.push(Flow {
                    name: m.name.unwrap_or_else(|| self.name_of(span)),
                    span,
                    from: m.from,
                    into: m.into,
                    place: m.place,
                    is_argument: m.is_argument,
                });
            }
        }
    }

    /// the functions carried since then are what a callback gets, see
    /// [`Flow::is_argument`].
    fn are_arguments(&mut self, since: usize) {
        for flow in &mut self.flows[since..] {
            flow.is_argument = true;
        }
    }

    /// one type for a place that several values end up in, like the elements of
    /// an array.
    fn merge(&mut self, so_far: Option<QalaType>, next: &QalaType, span: Span) -> QalaType {
        let Some(so_far) = so_far else {
            return next.clone();
        };
        so_far.join(next).unwrap_or_else(|| {
            self.require(next, &so_far, span);
            so_far
        })
    }

    fn fits(&self, from: &QalaType, into: &QalaType, moves: &mut Moves) -> bool {
        use QalaType::*;
        match (from, into) {
            (Unknown | Never, _) | (_, Unknown) => true,
            // two names for one array can both push to it, so what each of them
            // allows has to be the same.
            (Array(a, n), Array(b, m)) => {
                n == m && self.fits(a, b, moves) && self.fits(b, a, moves)
            }
            (Tuple(a), Tuple(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(a, b)| self.fits(a, b, moves))
            }
            (Option(a), Option(b)) => self.fits(a, b, moves),
            (Result(a, e), Result(b, f)) => self.fits(a, b, moves) && self.fits(e, f, moves),
            (
                Function {
                    params: takes,
                    returns: a,
                    effect,
                },
                Function {
                    params: given,
                    returns: b,
                    effect: allowed,
                },
            ) => {
                moves.values.push(Move {
                    name: None,
                    from: effect.clone(),
                    into: allowed.clone(),
                    place: "a function here".to_string(),
                    is_argument: false,
                });
                // whoever calls it will hand it what the new place says.
                let before = moves.values.len();
                let args = takes.len() == given.len()
                    && given.iter().zip(takes).all(|(g, t)| self.fits(g, t, moves));
                for m in &mut moves.values[before..] {
                    m.is_argument = true;
                }
                args && self.fits(a, b, moves)
            }
            (_, Named(Symbol(name))) if from != into => match self.decl(name) {
                Some(TypeDecl::Interface(methods)) => self.satisfies(from, name, methods, moves),
                _ => false,
            },
            _ => from == into,
        }
    }

    /// whether a type has every method an interface asks for.
    fn satisfies(
        &self,
        ty: &QalaType,
        interface: &str,
        wanted: &[Method],
        moves: &mut Moves,
    ) -> bool {
        if !matches!(ty, QalaType::Named(_) | QalaType::FileHandle) {
            return false;
        }
        let pair = (ty.display(), interface.to_string());
        if moves.assumed.contains(&pair) {
            return true;
        }
        moves.assumed.push(pair);
        let mut missing = Vec::new();
        let mut mismatched = Vec::new();
        for method in wanted {
            let Some((params, returns, effect)) = self.method(ty, &method.name) else {
                missing.push(method.name.clone());
                continue;
            };
            let mut inner = Moves {
                assumed: moves.assumed.clone(),
                ..Moves::default()
            };
            let same = params.len() == method.params.len()
                && method
                    .params
                    .iter()
                    .zip(&params)
                    .all(|(g, t)| self.fits(g, t, &mut inner))
                && self.fits(&returns, &method.returns, &mut inner);
            if !same {
                mismatched.push((
                    method.name.clone(),
                    signature_text(&method.params, &method.returns),
                    signature_text(&params, &returns),
                ));
                continue;
            }
            moves.values.append(&mut inner.values);
            moves.values.push(Move {
                name: Some(format!("{ty}.{}", method.name)),
                from: effect,
                into: method.says.map_or(Latent::unsaid(), Latent::known),
                place: format!("`{interface}.{}`", method.name),
                is_argument: false,
            });
        }
        if missing.is_empty() && mismatched.is_empty() {
            return true;
        }
        missing.sort();
        mismatched.sort();
        moves.unmet.get_or_insert(Unmet {
            ty: ty.display(),
            interface: interface.to_string(),
            missing,
            mismatched,
        });
        false
    }

    /// a type's method: what it takes besides `self`, what it returns, and what
    /// it can do.
    fn method(&self, ty: &QalaType, name: &str) -> Option<(Vec<QalaType>, QalaType, Latent)> {
        let QalaType::Named(Symbol(of)) = ty else {
            let io = Latent::known(EffectSet::io());
            let text = || Box::new(QalaType::Str);
            return match name {
                "read_all" => Some((Vec::new(), QalaType::Result(text(), text()), io)),
                "close" => Some((Vec::new(), QalaType::Void, io)),
                _ => None,
            };
        };
        if let Some(TypeDecl::Interface(methods)) = self.decl(of) {
            let method = methods.iter().find(|m| m.name == name)?;
            let effect = method.says.map_or(Latent::unsaid(), Latent::known);
            return Some((method.params.clone(), method.returns.clone(), effect));
        }
        let key = FnKey {
            type_name: Some(of.clone()),
            name: name.to_string(),
        };
        let signature = self.fns.get(&key).filter(|s| s.takes_self)?;
        let params = signature.params.iter().map(|p| p.ty.clone()).collect();
        Some((params, signature.returns.clone(), Latent::function(key)))
    }

    // ---- match -------------------------------------------------------------

    fn check_match(
        &mut self,
        scrutinee: &Expr,
        arms: &[ast::MatchArm],
        want: Option<&QalaType>,
        span: Span,
    ) -> TypedExpr {
        let scrutinee = self.infer(scrutinee, None);
        let on = scrutinee.ty().clone();
        let mut ty: Option<QalaType> = None;
        let mut typed = Vec::with_capacity(arms.len());
        for arm in arms {
            self.scopes.push(HashMap::new());
            let pattern = self.check_pattern(&arm.pattern, &on);
            let guard = arm
                .guard
                .as_ref()
                .map(|guard| self.check_expr(guard, &QalaType::Bool));
            let (body, body_ty) = match &arm.body {
                ast::MatchArmBody::Expr(e) => {
                    let e = match want {
                        Some(want) => self.check_expr(e, want),
                        None => self.infer(e, None),
                    };
                    let ty = e.ty().clone();
                    (TypedMatchArmBody::Expr(Box::new(e)), ty)
                }
                ast::MatchArmBody::Block(b) => {
                    let b = self.check_block(b, want);
                    if let Some(want) = want {
                        self.require(&b.ty, want, b.span);
                    }
                    let ty = b.ty.clone();
                    (TypedMatchArmBody::Block(b), ty)
                }
            };
            self.pop_scope();
            ty = Some(match (want, &body_ty) {
                (Some(want), found) if *found != QalaType::Never => want.clone(),
                _ => self.merge(ty.take(), &body_ty, arm.body.span()),
            });
            typed.push(TypedMatchArm {
                pattern,
                guard,
                body,
                span: arm.span,
            });
        }
        self.check_covered(&on, &typed, span);
        self.warn_about_guards(&typed, span);
        TypedExpr::Match {
            scrutinee: Box::new(scrutinee),
            arms: typed,
            ty: ty.unwrap_or(QalaType::Unknown),
            span,
        }
    }

    /// the variants a type has, with what each one holds. `bool` counts as two
    /// variants that hold nothing. `None` for a type with no such list.
    fn variants(&self, ty: &QalaType) -> Option<Vec<(String, Vec<QalaType>)>> {
        let one = |name: &str, held: &[&QalaType]| {
            (
                name.to_string(),
                held.iter().map(|ty| (*ty).clone()).collect(),
            )
        };
        match ty {
            QalaType::Named(Symbol(name)) => match self.decl(name) {
                Some(TypeDecl::Enum(variants)) => Some(variants.clone()),
                _ => None,
            },
            QalaType::Option(held) => Some(vec![one("Some", &[held]), one("None", &[])]),
            QalaType::Result(ok, err) => Some(vec![one("Ok", &[ok]), one("Err", &[err])]),
            QalaType::Bool => Some(vec![one("true", &[]), one("false", &[])]),
            _ => None,
        }
    }

    /// check a pattern against what it has to match and put its names in scope.
    /// the parser can't tell a bare `Red` from a new name, so that is settled
    /// here and the pattern comes back the way it was meant.
    fn check_pattern(&mut self, pattern: &Pattern, on: &QalaType) -> Pattern {
        let variants = self.variants(on).filter(|_| *on != QalaType::Bool);
        let find = |name: &str| {
            variants
                .iter()
                .flatten()
                .find(|(variant, _)| variant == name)
                .map(|(_, held)| held.clone())
        };
        let literal = match pattern {
            Pattern::Wildcard { .. } => return pattern.clone(),
            Pattern::Binding { name, span } => {
                match find(name) {
                    Some(held) if held.is_empty() => {}
                    Some(held) => self.type_error(
                        *span,
                        format!(
                            "variant `{name}` holds {}, so write `{name}({})`",
                            count(held.len(), "value"),
                            vec!["_"; held.len()].join(", ")
                        ),
                    ),
                    // a misspelled variant would match everything.
                    None if variants.is_some() && name.starts_with(char::is_uppercase) => {
                        self.type_error(
                            *span,
                            format!("variant `{name}` is not part of enum `{on}`"),
                        );
                    }
                    None => {
                        let local = Local {
                            ty: on.clone(),
                            span: *span,
                            used: false,
                            may_be_unused: true,
                        };
                        let scope = self.scopes.last_mut();
                        if scope.is_some_and(|s| s.insert(name.clone(), local).is_some()) {
                            self.type_error(*span, format!("`{name}` is in this pattern twice"));
                        }
                        return pattern.clone();
                    }
                }
                return Pattern::Variant {
                    name: name.clone(),
                    sub: Vec::new(),
                    span: *span,
                };
            }
            Pattern::Variant { name, sub, span } => {
                let held = find(name);
                match &held {
                    Some(held) if held.len() != sub.len() => self.type_error(
                        *span,
                        format!(
                            "variant `{name}` holds {}, and this pattern has {}",
                            count(held.len(), "value"),
                            sub.len()
                        ),
                    ),
                    None if variants.is_some() => self.type_error(
                        *span,
                        format!("variant `{name}` is not part of enum `{on}`"),
                    ),
                    None if *on != QalaType::Unknown => {
                        self.type_error(*span, format!("`{name}` can't match a `{on}`"));
                    }
                    _ => {}
                }
                let held = held.unwrap_or_default();
                let sub = sub
                    .iter()
                    .enumerate()
                    .map(|(i, p)| self.check_pattern(p, held.get(i).unwrap_or(&QalaType::Unknown)))
                    .collect();
                return Pattern::Variant {
                    name: name.clone(),
                    sub,
                    span: *span,
                };
            }
            Pattern::Int { .. } => QalaType::I64,
            Pattern::Float { .. } => QalaType::F64,
            Pattern::Byte { .. } => QalaType::Byte,
            Pattern::Str { .. } => QalaType::Str,
            Pattern::Bool { .. } => QalaType::Bool,
        };
        if variants.is_some() {
            self.type_error(pattern.span(), "literal pattern cannot match an enum value");
        } else if literal.join(on).is_none() {
            self.mismatch(pattern.span(), on.display(), &literal);
        }
        pattern.clone()
    }

    /// a `match` has to have an arm for everything. an arm with a guard doesn't
    /// count, since the guard can say no.
    fn check_covered(&mut self, on: &QalaType, arms: &[TypedMatchArm], span: Span) {
        if matches!(on, QalaType::Unknown | QalaType::Never) {
            return;
        }
        let rows: Vec<Vec<&Pattern>> = arms
            .iter()
            .filter(|arm| arm.guard.is_none())
            .map(|arm| vec![&arm.pattern])
            .collect();
        let mut missing = Vec::new();
        match self.variants(on) {
            Some(variants) => {
                for (name, held) in &variants {
                    let rows = narrow(&rows, name, held.len());
                    if rows.is_empty() {
                        missing.push(name.clone());
                    } else {
                        for case in self.uncovered(&rows, held) {
                            missing.push(format!("{name}({})", case.join(", ")));
                        }
                    }
                }
            }
            None if rows.iter().any(|row| is_catch_all(row[0])) => {}
            None => missing.push("_".to_string()),
        }
        if missing.is_empty() {
            return;
        }
        missing.sort();
        self.errors.push(match on {
            QalaType::Named(_) | QalaType::Option(_) | QalaType::Result(..)
                if self.variants(on).is_some() =>
            {
                QalaError::NonExhaustiveMatch {
                    span,
                    enum_name: on.display(),
                    missing,
                }
            }
            _ => QalaError::Type {
                span,
                message: format!(
                    "non-exhaustive match on `{on}`: add an arm for `{}`",
                    missing.join("` and `")
                ),
            },
        });
    }

    /// examples of values that no row matches. each row is one arm, with a
    /// pattern for each of the `types`.
    fn uncovered(&self, rows: &[Vec<&Pattern>], types: &[QalaType]) -> Vec<Vec<String>> {
        let Some((first, rest)) = types.split_first() else {
            return if rows.is_empty() {
                vec![Vec::new()]
            } else {
                Vec::new()
            };
        };
        // only look at variants one by one when some arm does.
        let split = rows.iter().any(|row| !is_catch_all(row[0]));
        let variants = self.variants(first).filter(|_| split);
        let Some(variants) = variants else {
            let rows: Vec<Vec<&Pattern>> = rows
                .iter()
                .filter(|row| is_catch_all(row[0]))
                .map(|row| row[1..].to_vec())
                .collect();
            return self
                .uncovered(&rows, rest)
                .into_iter()
                .map(|case| [vec!["_".to_string()], case].concat())
                .collect();
        };
        let mut cases = Vec::new();
        for (name, held) in &variants {
            let types: Vec<QalaType> = held.iter().chain(rest).cloned().collect();
            for mut case in self.uncovered(&narrow(rows, name, held.len()), &types) {
                let rest = case.split_off(held.len());
                let case = match case.is_empty() {
                    true => name.clone(),
                    false => format!("{name}({})", case.join(", ")),
                };
                cases.push([vec![case], rest].concat());
            }
            // a few examples are plenty, and there can be very many.
            if cases.len() > 4 {
                break;
            }
        }
        cases
    }

    fn warn_about_guards(&mut self, arms: &[TypedMatchArm], span: Span) {
        let mut guarded: Vec<Option<&String>> = arms
            .iter()
            .filter(|arm| arm.guard.is_some())
            .filter_map(|arm| match &arm.pattern {
                Pattern::Variant { name, .. } => Some(Some(name)),
                Pattern::Binding { .. } => Some(None),
                _ => None,
            })
            .collect();
        let all = guarded.len();
        guarded.sort();
        guarded.dedup();
        if guarded.len() < all {
            self.warn(
                "overlapping_guards",
                "multiple guarded arms cover the same pattern; only the first that matches will run"
                    .to_string(),
                span,
                None,
            );
        }
    }
}

/// the arms that still apply once the first value is known to be `variant`,
/// with the patterns for what it holds in place of the pattern for itself.
fn narrow<'p>(rows: &[Vec<&'p Pattern>], variant: &str, holds: usize) -> Vec<Vec<&'p Pattern>> {
    const ANYTHING: Pattern = Pattern::Wildcard {
        span: Span { start: 0, len: 0 },
    };
    rows.iter()
        .filter_map(|row| {
            let held: Vec<&Pattern> = match row[0] {
                Pattern::Wildcard { .. } | Pattern::Binding { .. } => vec![&ANYTHING; holds],
                // a pattern with the wrong number of values has had its error.
                Pattern::Variant { name, sub, .. } if name == variant => (0..holds)
                    .map(|i| sub.get(i).unwrap_or(&ANYTHING))
                    .collect(),
                Pattern::Bool { value, .. } if value.to_string() == variant => Vec::new(),
                _ => return None,
            };
            Some(held.into_iter().chain(row[1..].iter().copied()).collect())
        })
        .collect()
}

fn is_catch_all(pattern: &Pattern) -> bool {
    matches!(pattern, Pattern::Wildcard { .. } | Pattern::Binding { .. })
}

impl Method {
    /// the way it is written in the interface, for the error that asks for an
    /// effect.
    fn display(&self) -> String {
        let params: String = self.params.iter().map(|ty| format!(", {ty}")).collect();
        let returns = match &self.returns {
            QalaType::Void => String::new(),
            ty => format!(" -> {ty}"),
        };
        format!("fn {}(self{params}){returns}", self.name)
    }
}

fn signature_text(params: &[QalaType], returns: &QalaType) -> String {
    let params: String = params.iter().map(|ty| format!(", {ty}")).collect();
    format!("fn(self{params}) -> {returns}")
}

fn key_of(d: &ast::FnDecl) -> FnKey {
    FnKey {
        type_name: d.type_name.clone(),
        name: d.name.clone(),
    }
}

fn free(name: &str) -> FnKey {
    FnKey {
        type_name: None,
        name: name.to_string(),
    }
}

fn direct_call(key: FnKey, args: Vec<TypedExpr>, returns: QalaType, span: Span) -> TypedExpr {
    TypedExpr::Call {
        callee: Box::new(TypedExpr::Function {
            key,
            ty: QalaType::Unknown,
            span,
        }),
        args,
        ty: returns,
        span,
    }
}

/// when a call in a chain over several lines fails, it is on the line with the
/// function's name.
fn on_line_of(name: Span, mut call: TypedExpr) -> TypedExpr {
    if let TypedExpr::Call { callee, .. } = &mut call
        && let TypedExpr::Function { span, .. } = &mut **callee
    {
        *span = name;
    }
    call
}

fn is_builtin_variant(name: &str) -> bool {
    matches!(name, "Some" | "None" | "Ok" | "Err")
}

fn is_literal(expr: &Expr) -> bool {
    match expr {
        Expr::Int { .. }
        | Expr::Float { .. }
        | Expr::Byte { .. }
        | Expr::Str { .. }
        | Expr::Bool { .. } => true,
        Expr::Unary {
            op: UnaryOp::Neg,
            operand,
            ..
        } => matches!(**operand, Expr::Int { .. } | Expr::Float { .. }),
        _ => false,
    }
}

/// `1 argument`, `2 arguments`.
fn count(n: usize, what: &str) -> String {
    let s = if n == 1 { "" } else { "s" };
    format!("{n} {what}{s}")
}

/// parameters and result of the built-ins that take one set of types.
fn fixed_types(name: &str) -> Option<(Vec<QalaType>, QalaType)> {
    use QalaType::*;
    Some(match name {
        "print" | "println" => (vec![Str], Void),
        "sqrt" => (vec![F64], F64),
        "assert" => (vec![Bool], Void),
        "open" => (vec![Str], FileHandle),
        "close" => (vec![FileHandle], Void),
        _ => return None,
    })
}

/// the lines that asked not to hear about some warnings.
/// `// qala: allow(unused_var, shadowed_var)` on a line of its own covers the
/// line below it.
fn scan_allow_directives(src: &str) -> HashMap<usize, BTreeSet<String>> {
    let mut out: HashMap<usize, BTreeSet<String>> = HashMap::new();
    for (idx, line) in src.lines().enumerate() {
        let trimmed = line.trim_start();
        if !trimmed.starts_with("// qala: allow(") {
            continue;
        }
        let Some(body) = trimmed.strip_prefix("// qala: allow(") else {
            continue;
        };
        let Some(close_idx) = body.find(')') else {
            continue;
        };
        // anything after the `)` (besides whitespace) means the directive
        // is rejected.
        if !body[close_idx + 1..].trim().is_empty() {
            continue;
        }
        let cats_str = &body[..close_idx];
        let cats: BTreeSet<String> = cats_str
            .split(',')
            .map(|c| c.trim().to_string())
            .filter(|c| !c.is_empty())
            .collect();
        if cats.is_empty() {
            continue;
        }
        // the directive on source line `idx + 1` (1-based) applies to the
        // FOLLOWING line, which is `idx + 2`.
        out.insert(idx + 2, cats);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexer::Lexer;
    use crate::parser::Parser;

    /// everything the checker says about a program, errors first.
    fn said(src: &str) -> Vec<String> {
        let ast = Parser::parse(&Lexer::tokenize(src).expect(src)).expect(src);
        let checked = check(&ast, src);
        let errors = checked.errors.iter().map(QalaError::message);
        let warnings = checked.warnings.iter().map(|w| w.message.clone());
        errors.chain(warnings).collect()
    }

    /// the programs in `tests/programs` are the place for anything that runs.
    /// these are too small to be worth a file each.
    fn all_said(table: &[(&str, &[&str])]) {
        for (src, expected) in table {
            assert_eq!(said(src), *expected, "{src}");
        }
    }

    #[test]
    fn declarations() {
        all_said(&[
            ("", &[]),
            ("struct A { xs: [A] } enum E { One(E), Two }", &[]),
            ("struct A { x: Nope }", &["unknown type `Nope`"]),
            ("fn f(x: Nope) -> i64 { 0 }", &["unknown type `Nope`"]),
            ("struct A { x: A }", &["recursive struct: A -> A"]),
            ("struct A { x: (A, i64) }", &["recursive struct: A -> A"]),
            (
                "struct A { x: B } struct B { y: A }",
                &["recursive struct: A -> B -> A"],
            ),
            (
                "struct A { x: Nope } struct A { y: i64 }",
                &["unknown type `Nope`", "duplicate struct definition `A`"],
            ),
            (
                "fn f() { } fn f() { }",
                &["duplicate function definition `f`"],
            ),
            ("fn main(x: i64) { }", &["`main` can't take parameters"]),
            (
                "fn f(x: i64 = 1 + 1) { }",
                &["a default value has to be a literal"],
            ),
        ]);
    }

    #[test]
    fn expressions() {
        all_said(&[
            ("fn f(x: i64) -> i64 { x }", &[]),
            ("fn f(x: i64) -> str { x }", &["expected str, found i64"]),
            (
                "fn f() -> i64 { return \"no\" }",
                &["expected i64, found str"],
            ),
            (
                "fn f() -> i64 { }",
                &["function `f` is declared to return i64 but its body has no value"],
            ),
            ("fn f() { let _ = nope }", &["undefined name `nope`"]),
            // one mistake is one error, wherever its value goes next.
            (
                "fn f() -> i64 { let x = nope + 1 x * 2 }",
                &["undefined name `nope`"],
            ),
            (
                "fn f(a: i64, b: str) -> i64 { a + b }",
                &["expected i64, found str"],
            ),
            (
                "fn f() -> bool { 1 && 2 }",
                &["expected bool, found i64", "expected bool, found i64"],
            ),
            (
                "fn f(xs: [i64]) -> i64 { xs[\"x\"] }",
                &["expected i64, found str"],
            ),
            ("fn f(t: (i64, str)) -> str { t.1 }", &[]),
            (
                "fn f(t: (i64, str)) -> str { t.2 }",
                &["no field `2` on type `(i64, str)`"],
            ),
            (
                "fn o() -> Option<i64> { None } fn f() -> i64 { o() or \"no\" }",
                &["expected i64, found str"],
            ),
            (
                "fn r() -> Result<i64, str> { Ok(0) } fn f() -> i64 { r()? }",
                &[
                    "`?` outside a Result-returning or Option-returning function (return type is `i64`); change the return type to `Result<_, _>` or `Option<_>`",
                ],
            ),
            (
                "struct P { x: i64, y: i64 } fn f() -> P { P { x: 1, z: 2 } }",
                &[
                    "missing field(s) in struct literal `P`: y",
                    "no field `z` on struct `P`",
                ],
            ),
            (
                "fn f() -> f64 { abs(-3) + abs(1.5) }",
                &["expected i64, found f64"],
            ),
            (
                "fn f() -> bool { abs(true) }",
                &["expected i64 or f64, found bool"],
            ),
            // a loop outside, and nothing to leave from in here.
            (
                "fn f() { while true { defer { break } } }",
                &["`break` can't be used inside a deferred expression"],
            ),
        ]);
    }

    #[test]
    fn matches_and_interfaces() {
        all_said(&[
            (
                "enum S { A(i64), B, C } fn f(s: S) -> i64 { match s { A(n) => n, _ => 0 } }",
                &[],
            ),
            (
                "enum F { Zebra, Apple, Mango } fn f(v: F) -> i64 { match v { Zebra => 1 } }",
                &["non-exhaustive match on enum `F`: missing variants: Apple, Mango"],
            ),
            (
                "enum S { A(i64) } fn f(s: S) -> i64 { match s { B(x) => x, _ => 0 } }",
                &["variant `B` is not part of enum `S`"],
            ),
            // the return type says which `Mark` is meant.
            (
                "enum A { Mark, One } enum B { Mark, Two } fn f() -> B { return Mark }",
                &[],
            ),
            (
                "interface I { fn show(self) -> str } struct P { x: i64 }
                 fn P.show(self) -> str { \"p\" } fn f() -> I { P { x: 1 } }",
                &[],
            ),
            (
                "interface I { fn show(self) -> str } struct P { x: i64 }
                 fn f() -> I { P { x: 1 } }",
                &["type `P` does not satisfy interface `I`"],
            ),
        ]);
    }

    #[test]
    fn effects_of_function_values() {
        let rest = "fn loud(x: i64) -> i64 { println(\"{x}\") x }
                    fn quiet(f: fn(i64) -> i64 is pure) -> i64 is pure { f(1) }";
        for (src, expected) in [
            (
                "fn f() -> i64 is pure { quiet(abs_of) } fn abs_of(x: i64) -> i64 { abs(x) }",
                "",
            ),
            (
                "fn f() -> i64 { quiet(loud) }",
                "`loud` is io, but a function here can only be pure",
            ),
            (
                "fn f(g: fn(i64) -> i64) -> i64 { quiet(g) }",
                "nothing says what `g` can do, and a function here can only be pure",
            ),
            (
                "fn f() -> [i64] is pure { map([loud], quiet) }",
                "`quiet` is called with a function that is io here, and it only takes one that is pure",
            ),
            (
                "fn f() { let _: fn(fn(i64) -> i64) -> i64 = quiet }",
                "`quiet` only takes a function that is pure, and nothing says what it is called with here",
            ),
            // two names for one array could each push to it.
            (
                "fn f(a: [fn(i64) -> i64 is pure]) { let _: [fn(i64) -> i64] = a }",
                "nothing says what `a` can do, and a function here can only be pure",
            ),
        ] {
            let said = said(&format!("{src} {rest}"));
            assert_eq!(said.first().map_or("", String::as_str), expected, "{src}");
        }
    }

    #[test]
    fn warnings() {
        let never_closed = "resource `f` is acquired without a matching `defer close`";
        all_said(&[
            (
                "fn f() { let x = 1 let _ = 2 let _y = 3 }",
                &["unused variable `x`"],
            ),
            ("fn f(x: i64) { }", &[]),
            (
                "fn f() -> i64 { let x: i64 = 42 x }",
                &["redundant type annotation: `i64` matches the inferred type"],
            ),
            (
                "fn f() -> i64 { let x = 1 { let x = 2 x } }",
                &[
                    "unused variable `x`",
                    "`x` shadows a binding from an outer scope",
                ],
            ),
            (
                "fn f() { return let _ = 1 let _ = 2 }",
                &["unreachable statement after `return`, `break`, or `continue`"],
            ),
            (
                "fn f(v: i64) -> i64 { match v { x if x > 0 => 1, x if x > 10 => 2, _ => 3 } }",
                &[
                    "multiple guarded arms cover the same pattern; only the first that matches will run",
                ],
            ),
            (
                "fn f() { let f = open(\"x\") let _ = f.read_all() }",
                &[never_closed],
            ),
            ("fn f() { let f = open(\"x\") defer close(f) }", &[]),
            ("fn f() { let f = open(\"x\") defer f.close() }", &[]),
            (
                "fn f(a: bool) { if a { } else if a { let f = open(\"x\") let _ = f } }",
                &[never_closed],
            ),
        ]);
    }

    #[test]
    fn a_comment_turns_a_warning_off_for_the_line_below() {
        let unused = &["unused variable `x`"][..];
        let line = "let x = 1";
        for (above, below, expected) in [
            ("// qala: allow(unused_var)", line, &[][..]),
            ("// qala: allow( shadowed_var ,unused_var )", line, &[]),
            ("// qala: allow(shadowed_var)", line, unused),
            ("// qala: allow()", line, unused),
            ("// qala: allow(unused_var) for now", line, unused),
            ("let _ = 0 // qala: allow(unused_var)", line, unused),
            ("let _ = \"// qala: allow(unused_var)\"", line, unused),
            ("// qala: allow(unused_var)\n", line, unused),
            (
                "// qala: allow(unused_var)",
                "let x: i64 = \"no\"",
                &["expected i64, found str"],
            ),
        ] {
            let src = format!("fn main() {{\n{above}\n{below}\n}}");
            assert_eq!(said(&src), expected, "{src}");
        }
    }
}
