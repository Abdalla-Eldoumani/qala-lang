//! the functions every program has. they are written in Rust, and the bytecode
//! calls them by an id from [`STDLIB_FN_BASE`] up.
//!
//! the type checker has already looked at the arguments. they are checked again
//! here, because the VM doesn't trust its bytecode, and what doesn't fit is an
//! error like any other.

use crate::chunk::{ERR, NONE, OK, SOME};
use crate::effects::EffectSet;
use crate::errors::QalaError;
use crate::opcode::STDLIB_FN_BASE;
use crate::value::Value;
use crate::vm::{HeapObject, Vm};

type Native = fn(&mut Vm, &[Value]) -> Result<Value, QalaError>;

pub struct Builtin {
    /// the way a program calls it. `FileHandle.read_all` is a method.
    pub name: &'static str,
    /// what it does by itself. `map`, `filter` and `reduce` also do whatever
    /// the function they are given does.
    pub effect: EffectSet,
    run: Native,
}

/// every built-in. its place in this list plus [`STDLIB_FN_BASE`] is its id.
pub static BUILTINS: [Builtin; 15] = [
    builtin("print", EffectSet::io(), print),
    builtin("println", EffectSet::io(), println),
    builtin("sqrt", EffectSet::pure(), sqrt),
    builtin("abs", EffectSet::pure(), abs),
    builtin("assert", EffectSet::panic(), assert),
    builtin("len", EffectSet::pure(), len),
    builtin("push", EffectSet::alloc(), push),
    builtin("pop", EffectSet::alloc(), pop),
    builtin("type_of", EffectSet::pure(), type_of),
    builtin("open", EffectSet::io(), open),
    builtin("close", EffectSet::io(), close),
    builtin("map", EffectSet::pure(), map),
    builtin("filter", EffectSet::pure(), filter),
    builtin("reduce", EffectSet::pure(), reduce),
    builtin("FileHandle.read_all", EffectSet::io(), read_all),
];

const fn builtin(name: &'static str, effect: EffectSet, run: Native) -> Builtin {
    Builtin { name, effect, run }
}

/// the built-in with this name, and the id to call it by.
pub fn find(name: &str) -> Option<(u16, &'static Builtin)> {
    let at = BUILTINS.iter().position(|b| b.name == name)?;
    Some((STDLIB_FN_BASE + at as u16, &BUILTINS[at]))
}

pub fn by_id(id: u16) -> Option<&'static Builtin> {
    BUILTINS.get(id.checked_sub(STDLIB_FN_BASE)? as usize)
}

/// what a program gets when it calls `name` on a file. `f.close()` is another
/// way to write `close(f)`.
pub fn file_method(name: &str) -> Option<u16> {
    let name = if name == "close" {
        "close".to_string()
    } else {
        format!("FileHandle.{name}")
    };
    find(&name).map(|(id, _)| id)
}

pub fn dispatch(vm: &mut Vm, id: u16, args: &[Value]) -> Result<Value, QalaError> {
    match by_id(id) {
        Some(builtin) => (builtin.run)(vm, args),
        None => Err(vm.runtime_err(&format!("bad bytecode: there is no function {id}"))),
    }
}

/// the arguments, if there are as many as there should be.
fn take<const N: usize>(vm: &Vm, args: &[Value], name: &str) -> Result<[Value; N], QalaError> {
    args.try_into().map_err(|_| wrong(vm, name))
}

fn wrong(vm: &Vm, name: &str) -> QalaError {
    vm.runtime_err(&format!("bad bytecode: wrong arguments for `{name}`"))
}

fn variant(vm: &mut Vm, id: u16, holds: Vec<Value>) -> Result<Value, QalaError> {
    vm.alloc(HeapObject::Variant { id, holds })
}

fn print(vm: &mut Vm, args: &[Value]) -> Result<Value, QalaError> {
    let [value] = take(vm, args, "print")?;
    let text = vm.text_of(value);
    vm.console.push(text);
    Ok(Value::void())
}

fn println(vm: &mut Vm, args: &[Value]) -> Result<Value, QalaError> {
    let [value] = take(vm, args, "println")?;
    let text = vm.text_of(value);
    vm.console.push(text + "\n");
    Ok(Value::void())
}

fn sqrt(vm: &mut Vm, args: &[Value]) -> Result<Value, QalaError> {
    let [value] = take(vm, args, "sqrt")?;
    let x = value.as_f64().ok_or_else(|| wrong(vm, "sqrt"))?;
    Ok(Value::f64(x.sqrt()))
}

fn abs(vm: &mut Vm, args: &[Value]) -> Result<Value, QalaError> {
    let [value] = take(vm, args, "abs")?;
    if let Some(x) = value.as_f64() {
        return Ok(Value::f64(x.abs()));
    }
    let n = vm.as_int(value).ok_or_else(|| wrong(vm, "abs"))?;
    // the smallest i64 has no positive twin.
    let n = n.checked_abs();
    let n = n.ok_or_else(|| vm.runtime_err("integer overflow"))?;
    vm.int(n)
}

fn assert(vm: &mut Vm, args: &[Value]) -> Result<Value, QalaError> {
    let [value] = take(vm, args, "assert")?;
    match value.as_bool() {
        Some(true) => Ok(Value::void()),
        Some(false) => Err(vm.runtime_err("assertion failed")),
        None => Err(wrong(vm, "assert")),
    }
}

fn len(vm: &mut Vm, args: &[Value]) -> Result<Value, QalaError> {
    let [value] = take(vm, args, "len")?;
    let length = vm.length(value).ok_or_else(|| wrong(vm, "len"))?;
    vm.int(length as i64)
}

fn push(vm: &mut Vm, args: &[Value]) -> Result<Value, QalaError> {
    let [array, value] = take(vm, args, "push")?;
    vm.reserve_value()?;
    match vm.heap.get_mut(array) {
        Some(HeapObject::Array(items)) => items.push(value),
        _ => return Err(wrong(vm, "push")),
    }
    Ok(Value::void())
}

fn pop(vm: &mut Vm, args: &[Value]) -> Result<Value, QalaError> {
    let [array] = take(vm, args, "pop")?;
    let last = match vm.heap.get_mut(array) {
        Some(HeapObject::Array(items)) => items.pop(),
        _ => return Err(wrong(vm, "pop")),
    };
    match last {
        Some(value) => variant(vm, SOME, vec![value]),
        None => variant(vm, NONE, Vec::new()),
    }
}

fn type_of(vm: &mut Vm, args: &[Value]) -> Result<Value, QalaError> {
    let [value] = take(vm, args, "type_of")?;
    let name = vm.type_name(value);
    vm.alloc(HeapObject::Str(name))
}

/// a file that can't be opened still gives a handle. what went wrong waits in
/// it for `read_all`, which has a way to say so.
fn open(vm: &mut Vm, args: &[Value]) -> Result<Value, QalaError> {
    let [path] = take(vm, args, "open")?;
    let path = vm
        .as_str(path)
        .ok_or_else(|| wrong(vm, "open"))?
        .to_string();
    let content = (vm.open_file)(&path);
    vm.alloc(HeapObject::File {
        path,
        content,
        closed: false,
    })
}

fn close(vm: &mut Vm, args: &[Value]) -> Result<Value, QalaError> {
    let [file] = take(vm, args, "close")?;
    match vm.heap.get_mut(file) {
        Some(HeapObject::File { closed, .. }) => *closed = true,
        _ => return Err(wrong(vm, "close")),
    }
    Ok(Value::void())
}

fn read_all(vm: &mut Vm, args: &[Value]) -> Result<Value, QalaError> {
    let [file] = take(vm, args, "read_all")?;
    let (id, text) = match vm.heap.get_mut(file) {
        Some(HeapObject::File {
            path, closed: true, ..
        }) => (ERR, format!("{path} is already closed")),
        Some(HeapObject::File { content, .. }) => match content {
            Ok(text) => (OK, text.clone()),
            Err(why) => (ERR, why.clone()),
        },
        _ => return Err(wrong(vm, "read_all")),
    };
    let text = vm.alloc(HeapObject::Str(text))?;
    variant(vm, id, vec![text])
}

/// element `at` of an array. the function `map` calls may have made the array
/// shorter, and then there is none.
fn element(vm: &Vm, array: Value, at: usize) -> Option<Value> {
    vm.as_array(array)?.get(at).copied()
}

fn map(vm: &mut Vm, args: &[Value]) -> Result<Value, QalaError> {
    let [array, function] = take(vm, args, "map")?;
    let count = vm.as_array(array).ok_or_else(|| wrong(vm, "map"))?.len();
    let start = vm.held.len();
    for at in 0..count {
        let Some(item) = element(vm, array, at) else {
            break;
        };
        let result = vm.call_back(function, &[item])?;
        vm.held.push(result);
    }
    let results = vm.held.split_off(start);
    vm.alloc(HeapObject::Array(results))
}

fn filter(vm: &mut Vm, args: &[Value]) -> Result<Value, QalaError> {
    let [array, function] = take(vm, args, "filter")?;
    let count = vm.as_array(array).ok_or_else(|| wrong(vm, "filter"))?.len();
    let start = vm.held.len();
    for at in 0..count {
        let Some(item) = element(vm, array, at) else {
            break;
        };
        vm.held.push(item);
        let keep = vm.call_back(function, &[item])?;
        if !keep.as_bool().ok_or_else(|| wrong(vm, "filter"))? {
            vm.held.pop();
        }
    }
    let kept = vm.held.split_off(start);
    vm.alloc(HeapObject::Array(kept))
}

fn reduce(vm: &mut Vm, args: &[Value]) -> Result<Value, QalaError> {
    let [array, first, function] = take(vm, args, "reduce")?;
    let count = vm.as_array(array).ok_or_else(|| wrong(vm, "reduce"))?.len();
    let mut total = first;
    for at in 0..count {
        let Some(item) = element(vm, array, at) else {
            break;
        };
        total = vm.call_back(function, &[total, item])?;
    }
    Ok(total)
}
