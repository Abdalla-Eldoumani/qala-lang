//! runs bytecode: a stack of values, a frame for every call, and a heap.
//!
//! nothing here panics, whatever the bytecode says. the same code runs in a
//! browser tab, where a panic is the end of it. so every index is checked, and
//! what goes wrong is a [`QalaError::Runtime`] with the line it happened on.

use crate::chunk::Program;
use crate::effects::EffectSet;
use crate::errors::QalaError;
use crate::opcode::{Opcode, STDLIB_FN_BASE};
use crate::span::{LineIndex, Span};
use crate::stdlib;
use crate::value::{ConstValue, Value};
use std::cmp::Ordering;

/// a call takes a frame and none of the host's own stack, so this is only here
/// to stop a function that calls itself for ever.
const MAX_FRAMES: usize = 1024;
/// `map` calling a function that uses `map` does take the host's stack, and in
/// a browser that is about 1 MB.
const MAX_CALLBACKS: usize = 100;
const MAX_STACK: usize = 65_536;
/// how much a program can hold on to, in bytes.
const MAX_HEAP: usize = 64 << 20;
/// how many bytes a program can add before the first look for some to free.
const SWEEP_AFTER: usize = 1 << 20;
/// a value can hold itself, so printing one and comparing two has to end
/// somewhere.
const MAX_TEXT: usize = 1 << 20;
const MAX_COMPARED: usize = 1 << 24;

/// gives back what is in the file with this name, or why it can't.
pub type OpenFile = fn(&str) -> Result<String, String>;

/// what a [`Value`] can only point at, because it takes more than eight bytes.
#[derive(Clone, PartialEq)]
pub enum HeapObject {
    /// an integer that needs more than 48 bits.
    Int(i64),
    Str(String),
    Array(Vec<Value>),
    Tuple(Vec<Value>),
    /// the id is a place in [`Program::structs`].
    Struct {
        id: u16,
        fields: Vec<Value>,
    },
    /// the id is a place in [`Program::enum_variant_names`].
    Variant {
        id: u16,
        holds: Vec<Value>,
    },
    File {
        path: String,
        content: Result<String, String>,
        closed: bool,
    },
}

impl HeapObject {
    fn bytes(&self) -> usize {
        let holds = match self {
            HeapObject::Str(s) => s.len(),
            HeapObject::File { path, content, .. } => {
                path.len() + content.as_ref().map_or(0, String::len)
            }
            _ => size_of_val(self.values()),
        };
        size_of::<HeapObject>() + holds
    }

    fn values(&self) -> &[Value] {
        match self {
            HeapObject::Array(values)
            | HeapObject::Tuple(values)
            | HeapObject::Struct { fields: values, .. }
            | HeapObject::Variant { holds: values, .. } => values,
            HeapObject::Int(_) | HeapObject::Str(_) | HeapObject::File { .. } => &[],
        }
    }
}

/// where the objects are. nothing counts who still uses one. when enough has
/// been added, [`Vm::sweep`] finds the ones nobody can reach any more.
pub struct Heap {
    objects: Vec<Option<HeapObject>>,
    free: Vec<u32>,
    bytes: usize,
    sweep_at: usize,
    /// sweep before every instruction, to find out if anything goes missing.
    #[cfg(test)]
    eager: bool,
}

impl Heap {
    fn new() -> Self {
        Heap {
            objects: Vec::new(),
            free: Vec::new(),
            bytes: 0,
            sweep_at: SWEEP_AFTER,
            #[cfg(test)]
            eager: false,
        }
    }

    /// `None` when the heap is full.
    fn alloc(&mut self, object: HeapObject) -> Option<Value> {
        self.reserve(object.bytes())?;
        let slot = self.free.pop().unwrap_or(self.objects.len() as u32);
        match self.objects.get_mut(slot as usize) {
            Some(empty) => *empty = Some(object),
            None => self.objects.push(Some(object)),
        }
        Some(Value::pointer(slot))
    }

    fn reserve(&mut self, bytes: usize) -> Option<()> {
        let total = self.bytes.checked_add(bytes)?;
        (total <= MAX_HEAP).then(|| self.bytes = total)
    }

    fn get(&self, value: Value) -> Option<&HeapObject> {
        self.objects.get(value.as_pointer()? as usize)?.as_ref()
    }

    pub(crate) fn get_mut(&mut self, value: Value) -> Option<&mut HeapObject> {
        self.objects.get_mut(value.as_pointer()? as usize)?.as_mut()
    }

    /// drop every object that can't be reached from `roots`. returns the files
    /// among them that are still open.
    fn sweep(&mut self, roots: Vec<Value>) -> Vec<String> {
        let mut todo = roots;
        let mut reached = vec![false; self.objects.len()];
        while let Some(value) = todo.pop() {
            if let Some(slot) = value.as_pointer()
                && let Some(seen) = reached.get_mut(slot as usize)
                && !std::mem::replace(seen, true)
                && let Some(object) = self.get(value)
            {
                todo.extend(object.values());
            }
        }
        let mut open = Vec::new();
        self.bytes = 0;
        for (slot, reached) in reached.into_iter().enumerate() {
            let Some(object) = &self.objects[slot] else {
                continue;
            };
            if reached {
                self.bytes += object.bytes();
                continue;
            }
            open.extend(open_file(object));
            self.objects[slot] = None;
            self.free.push(slot as u32);
        }
        // the more there is, the longer a sweep takes and the less often it
        // should run. half of what is left always stays in reach of one.
        let more = self.bytes.min((MAX_HEAP - self.bytes) / 2);
        self.sweep_at = self.bytes + more.max(SWEEP_AFTER);
        open
    }
}

fn open_file(object: &HeapObject) -> Option<String> {
    match object {
        HeapObject::File {
            path,
            closed: false,
            ..
        } => Some(path.clone()),
        _ => None,
    }
}

/// a function that is running.
struct Frame {
    /// which function, by its place in [`Program::chunks`].
    chunk: usize,
    /// the place of the next instruction.
    ip: usize,
    /// how high the stack was when it was called.
    base: usize,
    /// its variables, by slot. the arguments come first.
    locals: Vec<Value>,
}

impl Frame {
    fn new(chunk: usize) -> Frame {
        Frame {
            chunk,
            ip: 0,
            base: 0,
            locals: Vec::new(),
        }
    }
}

/// a value for the playground to draw.
#[derive(Debug, Clone, serde::Serialize)]
pub struct StateValue {
    pub rendered: String,
    pub type_name: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct NamedValue {
    pub name: String,
    pub value: StateValue,
}

/// everything the playground shows between two steps.
#[derive(Debug, Clone, serde::Serialize)]
pub struct VmState {
    /// the function that is running, by its place in [`Program::chunks`].
    pub chunk_index: usize,
    /// the place of the next instruction.
    pub ip: usize,
    /// the line that instruction came from. 0 when there is none left.
    pub current_line: usize,
    /// the last value is on top.
    pub stack: Vec<StateValue>,
    /// the variables the program can name at this point.
    pub variables: Vec<NamedValue>,
    pub console: Vec<String>,
    /// files that were never closed.
    pub leak_log: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepOutcome {
    Ran,
    Halted,
}

pub struct Vm {
    program: Program,
    src: String,
    stack: Vec<Value>,
    frames: Vec<Frame>,
    pub(crate) heap: Heap,
    /// what a built-in works with while it calls back into the program. it has
    /// to be in sight of [`Vm::sweep`].
    pub(crate) held: Vec<Value>,
    callbacks: usize,
    /// how many more instructions may run.
    fuel: u64,
    /// set for `comptime`, which can't reach outside the compiler.
    sealed: bool,
    /// one entry for each `print` or `println`.
    pub(crate) console: Vec<String>,
    leak_log: Vec<String>,
    /// where `open` gets its files. there are none unless this says so, because
    /// a program also has to run in a browser.
    pub open_file: OpenFile,
    /// the REPL lines that worked, and how much they print when they run again.
    repl_history: Vec<String>,
    repl_printed: usize,
}

impl Vm {
    pub fn new(program: Program, src: String) -> Vm {
        Vm {
            frames: program.main.map(Frame::new).into_iter().collect(),
            program,
            src,
            stack: Vec::new(),
            heap: Heap::new(),
            held: Vec::new(),
            callbacks: 0,
            fuel: u64::MAX,
            sealed: false,
            console: Vec::new(),
            leak_log: Vec::new(),
            open_file: |_| Ok(String::new()),
            repl_history: Vec::new(),
            repl_printed: 0,
        }
    }

    /// a VM for [`Vm::repl_eval`], with nothing to run yet.
    pub fn new_repl() -> Vm {
        Vm::new(Program::new(), String::new())
    }

    /// run to the end, or to the first thing that goes wrong.
    pub fn run(&mut self) -> Result<(), QalaError> {
        while self.step()? == StepOutcome::Ran {}
        Ok(())
    }

    /// run one instruction. a built-in that calls back, like `map`, is one
    /// instruction with everything it calls.
    pub fn step(&mut self) -> Result<StepOutcome, QalaError> {
        if self.frames.is_empty() {
            return match self.program.main {
                Some(_) => Ok(StepOutcome::Halted),
                None => Err(self.runtime_err("there is no `main` function to run")),
            };
        }
        self.dispatch()
    }

    /// what the program has printed since the last call.
    pub fn take_output(&mut self) -> Vec<String> {
        std::mem::take(&mut self.console)
    }

    /// the files that were never closed, once the program is done.
    pub fn leaks(&self) -> &[String] {
        &self.leak_log
    }

    /// run one compiled chunk and give back its value as a constant, for
    /// `comptime`. the program is only borrowed, in the sense that it comes
    /// back with the answer.
    pub(crate) fn evaluate(
        program: Program,
        chunk: usize,
        fuel: u64,
    ) -> (Result<ConstValue, QalaError>, Program) {
        let mut vm = Vm::new(program, String::new());
        vm.frames = vec![Frame::new(chunk)];
        vm.fuel = fuel;
        vm.sealed = true;
        let mut result = Ok(StepOutcome::Ran);
        while result == Ok(StepOutcome::Ran) {
            result = vm.dispatch();
        }
        let answer = result.and_then(|_| {
            let value = vm.pop()?;
            vm.as_constant(value)
        });
        (answer, vm.program)
    }

    fn as_constant(&self, value: Value) -> Result<ConstValue, QalaError> {
        if let Some(n) = self.as_int(value) {
            return Ok(ConstValue::I64(n));
        }
        if let Some(HeapObject::Str(s)) = self.heap.get(value) {
            return Ok(ConstValue::Str(s.clone()));
        }
        value
            .as_f64()
            .map(ConstValue::F64)
            .or(value.as_bool().map(ConstValue::Bool))
            .or(value.as_byte().map(ConstValue::Byte))
            .or(value.as_function().map(ConstValue::Function))
            .or(value.is_void().then_some(ConstValue::Void))
            .ok_or_else(|| QalaError::ComptimeResultNotConstable {
                span: Span::new(0, 0),
                type_name: self.type_name(value),
            })
    }

    // ---- errors ------------------------------------------------------------

    /// an error on the line that is running.
    pub(crate) fn runtime_err(&self, message: &str) -> QalaError {
        QalaError::Runtime {
            span: self.line_span().unwrap_or(Span::new(0, 0)),
            message: message.to_string(),
        }
    }

    /// the text of the line that is running, without the spaces around it.
    fn line_span(&self) -> Option<Span> {
        let frame = self.frames.last()?;
        let chunk = self.program.chunks.get(frame.chunk)?;
        // `ip` is already past the instruction that is running.
        let line = *chunk.source_lines.get(frame.ip.saturating_sub(1))?;
        LineIndex::new(&self.src).line_span(&self.src, line as usize)
    }

    // ---- the stack and the heap --------------------------------------------

    fn push(&mut self, value: Value) -> Result<(), QalaError> {
        if self.stack.len() >= MAX_STACK {
            return Err(self.runtime_err("this needs too many values at once"));
        }
        self.stack.push(value);
        Ok(())
    }

    fn pop(&mut self) -> Result<Value, QalaError> {
        self.stack
            .pop()
            .ok_or_else(|| self.runtime_err("bad bytecode: the stack is empty"))
    }

    /// the last `n` values, in the order they were pushed.
    fn pop_n(&mut self, n: usize) -> Result<Vec<Value>, QalaError> {
        match self.stack.len().checked_sub(n) {
            Some(at) => Ok(self.stack.split_off(at)),
            None => Err(self.runtime_err("bad bytecode: the stack is empty")),
        }
    }

    pub(crate) fn alloc(&mut self, object: HeapObject) -> Result<Value, QalaError> {
        self.heap.alloc(object).ok_or_else(|| self.out_of_memory())
    }

    /// make sure an array can grow by one.
    pub(crate) fn reserve_value(&mut self) -> Result<(), QalaError> {
        self.heap
            .reserve(size_of::<Value>())
            .ok_or_else(|| self.out_of_memory())
    }

    fn out_of_memory(&self) -> QalaError {
        self.runtime_err(&format!(
            "out of memory: a program can use {} MB",
            MAX_HEAP >> 20
        ))
    }

    pub(crate) fn int(&mut self, n: i64) -> Result<Value, QalaError> {
        match Value::small_int(n) {
            Some(value) => Ok(value),
            None => self.alloc(HeapObject::Int(n)),
        }
    }

    pub(crate) fn as_int(&self, value: Value) -> Option<i64> {
        value.as_small_int().or_else(|| match self.heap.get(value) {
            Some(HeapObject::Int(n)) => Some(*n),
            _ => None,
        })
    }

    pub(crate) fn as_str(&self, value: Value) -> Option<&str> {
        match self.heap.get(value) {
            Some(HeapObject::Str(s)) => Some(s),
            _ => None,
        }
    }

    pub(crate) fn as_array(&self, value: Value) -> Option<&[Value]> {
        match self.heap.get(value) {
            Some(HeapObject::Array(items)) => Some(items),
            _ => None,
        }
    }

    /// how many values an array holds, or characters a string.
    pub(crate) fn length(&self, value: Value) -> Option<usize> {
        match self.heap.get(value)? {
            HeapObject::Array(items) => Some(items.len()),
            HeapObject::Str(s) => Some(s.chars().count()),
            _ => None,
        }
    }

    fn expected(&self, what: &str) -> QalaError {
        self.runtime_err(&format!("bad bytecode: expected {what}"))
    }

    fn pop_int(&mut self) -> Result<i64, QalaError> {
        let value = self.pop()?;
        self.as_int(value)
            .ok_or_else(|| self.expected("an integer"))
    }

    fn pop_f64(&mut self) -> Result<f64, QalaError> {
        let value = self.pop()?;
        value.as_f64().ok_or_else(|| self.expected("a float"))
    }

    fn pop_bool(&mut self) -> Result<bool, QalaError> {
        let value = self.pop()?;
        value.as_bool().ok_or_else(|| self.expected("a bool"))
    }

    fn sweep(&mut self) {
        let locals = self.frames.iter().flat_map(|frame| &frame.locals);
        let roots = self.stack.iter().chain(&self.held).chain(locals);
        let open = self.heap.sweep(roots.copied().collect());
        self.leaked(open);
    }

    fn leaked(&mut self, files: Vec<String>) {
        let message = |path| format!("file handle for {path} dropped without close");
        self.leak_log.extend(files.into_iter().map(message));
    }

    // ---- running -----------------------------------------------------------

    /// read the next instruction and move past it. the operands are a `u16` and
    /// whatever comes after it, and 0 where there is none.
    fn fetch(&mut self) -> Result<(Opcode, u16, u16), QalaError> {
        let decoded = self.frames.last_mut().and_then(|frame| {
            let code = &self.program.chunks.get(frame.chunk)?.code;
            let op = Opcode::from_u8(*code.get(frame.ip)?)?;
            let end = frame.ip + 1 + op.operand_bytes() as usize;
            let (a, b) = match *code.get(frame.ip + 1..end)? {
                [] => (0, 0),
                [a] => (u16::from(a), 0),
                [a, b] => (u16::from_le_bytes([a, b]), 0),
                [a, b, c] => (u16::from_le_bytes([a, b]), u16::from(c)),
                [a, b, c, d] => (u16::from_le_bytes([a, b]), u16::from_le_bytes([c, d])),
                _ => return None,
            };
            frame.ip = end;
            Some((op, a, b))
        });
        decoded.ok_or_else(|| self.runtime_err("bad bytecode: this isn't an instruction"))
    }

    fn dispatch(&mut self) -> Result<StepOutcome, QalaError> {
        if self.heap.bytes >= self.heap.sweep_at {
            self.sweep();
        }
        #[cfg(test)]
        if self.heap.eager {
            self.sweep();
        }
        if self.fuel == 0 {
            return Err(QalaError::ComptimeBudgetExceeded {
                span: Span::new(0, 0),
            });
        }
        self.fuel -= 1;
        let (op, a, b) = self.fetch()?;
        match op {
            Opcode::Const => self.constant(a)?,
            Opcode::Pop => {
                self.pop()?;
            }
            Opcode::Dup => {
                let top = self.pop()?;
                self.push(top)?;
                self.push(top)?;
            }
            Opcode::GetLocal => {
                let slot = self.frames.last().and_then(|f| f.locals.get(a as usize));
                let value = slot.copied().filter(|value| !value.is_unset());
                let value = value.ok_or_else(|| self.expected("a variable"))?;
                self.push(value)?;
            }
            Opcode::SetLocal => {
                let value = self.pop()?;
                if let Some(frame) = self.frames.last_mut() {
                    let slot = a as usize;
                    if slot >= frame.locals.len() {
                        frame.locals.resize(slot + 1, Value::unset());
                    }
                    frame.locals[slot] = value;
                }
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div | Opcode::Mod => {
                self.int_arithmetic(op)?;
            }
            Opcode::Neg => {
                let n = self.pop_int()?.checked_neg();
                let n = n.ok_or_else(|| self.runtime_err("integer overflow"))?;
                let n = self.int(n)?;
                self.push(n)?;
            }
            Opcode::FAdd => self.float_arithmetic(|x, y| x + y)?,
            Opcode::FSub => self.float_arithmetic(|x, y| x - y)?,
            Opcode::FMul => self.float_arithmetic(|x, y| x * y)?,
            Opcode::FDiv => self.float_arithmetic(|x, y| x / y)?,
            Opcode::FMod => self.float_arithmetic(|x, y| x % y)?,
            Opcode::FNeg => {
                let x = self.pop_f64()?;
                self.push(Value::f64(-x))?;
            }
            Opcode::Eq | Opcode::Ne | Opcode::Lt | Opcode::Le | Opcode::Gt | Opcode::Ge => {
                self.compare(op)?;
            }
            Opcode::FEq => self.compare_floats(|x, y| x == y)?,
            Opcode::FNe => self.compare_floats(|x, y| x != y)?,
            Opcode::FLt => self.compare_floats(|x, y| x < y)?,
            Opcode::FLe => self.compare_floats(|x, y| x <= y)?,
            Opcode::FGt => self.compare_floats(|x, y| x > y)?,
            Opcode::FGe => self.compare_floats(|x, y| x >= y)?,
            Opcode::Not => {
                let b = self.pop_bool()?;
                self.push(Value::bool(!b))?;
            }
            Opcode::Jump => self.jump(a),
            Opcode::JumpIfFalse => {
                if !self.pop_bool()? {
                    self.jump(a);
                }
            }
            Opcode::JumpIfTrue => {
                if self.pop_bool()? {
                    self.jump(a);
                }
            }
            Opcode::Call => self.call(a, b as usize)?,
            Opcode::CallValue => {
                // the function waits under its arguments.
                let at = self.stack.len().checked_sub(a as usize + 1);
                let function = at.and_then(|at| self.stack.remove(at).as_function());
                let id = function.ok_or_else(|| self.expected("a function"))?;
                self.call(id, a as usize)?;
            }
            Opcode::CallMethod => {
                let at = self.stack.len().checked_sub(b as usize);
                let method = at.and_then(|at| self.method(*self.stack.get(at)?, a));
                let id = method.ok_or_else(|| self.expected("a method"))?;
                self.call(id, b as usize)?;
            }
            Opcode::Return => return self.leave(),
            Opcode::MakeArray => {
                let items = self.pop_n(a as usize)?;
                self.push_object(HeapObject::Array(items))?;
            }
            Opcode::MakeTuple => {
                let items = self.pop_n(a as usize)?;
                self.push_object(HeapObject::Tuple(items))?;
            }
            Opcode::MakeRange => self.make_range(a != 0)?,
            Opcode::MakeStruct => {
                let info = self.program.structs.get(a as usize);
                let count = info.map(|info| info.field_count as usize);
                let count = count.ok_or_else(|| self.expected("a struct"))?;
                let fields = self.pop_n(count)?;
                self.push_object(HeapObject::Struct { id: a, fields })?;
            }
            Opcode::MakeEnumVariant => {
                let holds = self.pop_n(b as usize)?;
                self.push_object(HeapObject::Variant { id: a, holds })?;
            }
            Opcode::Index => {
                let at = self.pop_int()?;
                let array = self.pop()?;
                let items = self
                    .as_array(array)
                    .ok_or_else(|| self.expected("an array"))?;
                let item = usize::try_from(at).ok().and_then(|at| items.get(at));
                let item = item.copied().ok_or_else(|| {
                    let length = items.len();
                    self.runtime_err(&format!(
                        "array index {at} out of bounds for length {length}"
                    ))
                })?;
                self.push(item)?;
            }
            Opcode::Field => {
                let value = self.pop()?;
                let field = match self.heap.get(value) {
                    Some(HeapObject::Struct { fields, .. } | HeapObject::Tuple(fields)) => {
                        fields.get(a as usize).copied()
                    }
                    _ => None,
                };
                let field = field.ok_or_else(|| self.expected("a field"))?;
                self.push(field)?;
            }
            Opcode::Len => {
                let value = self.pop()?;
                let length = self.length(value);
                let length = length.ok_or_else(|| self.expected("an array"))?;
                let length = self.int(length as i64)?;
                self.push(length)?;
            }
            Opcode::ToStr => {
                let value = self.pop()?;
                let text = self.text_of(value);
                self.push_object(HeapObject::Str(text))?;
            }
            Opcode::ConcatN => {
                let mut text = String::new();
                for part in self.pop_n(a as usize)? {
                    text.push_str(&self.text_of(part));
                    if text.len() > MAX_HEAP {
                        return Err(self.out_of_memory());
                    }
                }
                self.push_object(HeapObject::Str(text))?;
            }
            Opcode::MatchVariant => {
                let value = self.pop()?;
                match self.heap.get(value) {
                    Some(HeapObject::Variant { id, holds }) if *id == a => {
                        for value in holds.clone() {
                            self.push(value)?;
                        }
                    }
                    Some(HeapObject::Variant { .. }) => {
                        self.push(value)?;
                        self.jump(b);
                    }
                    _ => return Err(self.expected("an enum")),
                }
            }
            Opcode::Halt => return Ok(StepOutcome::Halted),
        }
        Ok(StepOutcome::Ran)
    }

    fn push_object(&mut self, object: HeapObject) -> Result<(), QalaError> {
        let value = self.alloc(object)?;
        self.push(value)
    }

    fn constant(&mut self, index: u16) -> Result<(), QalaError> {
        let chunk = self
            .frames
            .last()
            .and_then(|f| self.program.chunks.get(f.chunk));
        let constant = chunk.and_then(|chunk| chunk.constants.get(index as usize));
        let value = match constant.cloned() {
            Some(ConstValue::I64(n)) => self.int(n)?,
            Some(ConstValue::F64(x)) => Value::f64(x),
            Some(ConstValue::Bool(b)) => Value::bool(b),
            Some(ConstValue::Byte(b)) => Value::byte(b),
            Some(ConstValue::Void) => Value::void(),
            Some(ConstValue::Function(id)) => Value::function(id),
            Some(ConstValue::Str(s)) => self.alloc(HeapObject::Str(s))?,
            None => return Err(self.expected("a constant")),
        };
        self.push(value)
    }

    /// a target outside the code is caught by the next [`Vm::fetch`].
    fn jump(&mut self, offset: u16) {
        if let Some(frame) = self.frames.last_mut() {
            frame.ip = frame.ip.wrapping_add_signed(offset as i16 as isize);
        }
    }

    // ---- arithmetic and comparing ------------------------------------------

    fn int_arithmetic(&mut self, op: Opcode) -> Result<(), QalaError> {
        let b = self.pop_int()?;
        let a = self.pop_int()?;
        let result = match op {
            Opcode::Add => a.checked_add(b),
            Opcode::Sub => a.checked_sub(b),
            Opcode::Mul => a.checked_mul(b),
            Opcode::Div if b == 0 => return Err(self.runtime_err("division by zero")),
            Opcode::Div => a.checked_div(b),
            _ if b == 0 => return Err(self.runtime_err("modulo by zero")),
            _ => a.checked_rem(b),
        };
        let result = result.ok_or_else(|| self.runtime_err("integer overflow"))?;
        let result = self.int(result)?;
        self.push(result)
    }

    fn float_arithmetic(&mut self, op: fn(f64, f64) -> f64) -> Result<(), QalaError> {
        let b = self.pop_f64()?;
        let a = self.pop_f64()?;
        self.push(Value::f64(op(a, b)))
    }

    fn compare_floats(&mut self, op: fn(f64, f64) -> bool) -> Result<(), QalaError> {
        let b = self.pop_f64()?;
        let a = self.pop_f64()?;
        self.push(Value::bool(op(a, b)))
    }

    fn compare(&mut self, op: Opcode) -> Result<(), QalaError> {
        let b = self.pop()?;
        let a = self.pop()?;
        let answer = match op {
            Opcode::Eq => self.same(a, b)?,
            Opcode::Ne => !self.same(a, b)?,
            Opcode::Lt => self.order(a, b)?.is_lt(),
            Opcode::Le => self.order(a, b)?.is_le(),
            Opcode::Gt => self.order(a, b)?.is_gt(),
            _ => self.order(a, b)?.is_ge(),
        };
        self.push(Value::bool(answer))
    }

    /// whether two values are equal, all the way down.
    fn same(&self, a: Value, b: Value) -> Result<bool, QalaError> {
        let mut todo = vec![(a, b)];
        let mut compared = 0;
        while let Some((a, b)) = todo.pop() {
            if let (Some(x), Some(y)) = (a.as_f64(), b.as_f64()) {
                if x != y {
                    return Ok(false);
                }
                continue;
            }
            if a == b {
                continue;
            }
            use HeapObject::{Array, Int, Str, Struct, Tuple, Variant};
            let (xs, ys) = match (self.heap.get(a), self.heap.get(b)) {
                (Some(Int(x)), Some(Int(y))) if x == y => continue,
                (Some(Str(x)), Some(Str(y))) if x == y => continue,
                (Some(Array(x)), Some(Array(y))) | (Some(Tuple(x)), Some(Tuple(y))) => (x, y),
                (Some(Struct { id: a, fields: x }), Some(Struct { id: b, fields: y }))
                | (Some(Variant { id: a, holds: x }), Some(Variant { id: b, holds: y }))
                    if a == b =>
                {
                    (x, y)
                }
                _ => return Ok(false),
            };
            if xs.len() != ys.len() {
                return Ok(false);
            }
            compared += xs.len();
            if compared > MAX_COMPARED {
                return Err(self.runtime_err("these values are too big to compare"));
            }
            todo.extend(xs.iter().copied().zip(ys.iter().copied()));
        }
        Ok(true)
    }

    fn order(&self, a: Value, b: Value) -> Result<Ordering, QalaError> {
        let ints = self.as_int(a).zip(self.as_int(b)).map(|(a, b)| a.cmp(&b));
        let strs = || self.as_str(a).zip(self.as_str(b)).map(|(a, b)| a.cmp(b));
        let bytes = || a.as_byte().zip(b.as_byte()).map(|(a, b)| a.cmp(&b));
        let bools = || a.as_bool().zip(b.as_bool()).map(|(a, b)| a.cmp(&b));
        ints.or_else(strs)
            .or_else(bytes)
            .or_else(bools)
            .ok_or_else(|| self.expected("two values that have an order"))
    }

    fn make_range(&mut self, inclusive: bool) -> Result<(), QalaError> {
        let end = self.pop_int()?;
        let start = self.pop_int()?;
        let count = i128::from(end) - i128::from(start) + i128::from(inclusive);
        let count = usize::try_from(count.max(0)).unwrap_or(usize::MAX);
        // ask first. building it could already be too much.
        if count > MAX_HEAP / size_of::<Value>() {
            return Err(self.out_of_memory());
        }
        let mut items = Vec::with_capacity(count);
        for n in 0..count as i64 {
            items.push(self.int(start + n)?);
        }
        self.push_object(HeapObject::Array(items))
    }

    // ---- calls -------------------------------------------------------------

    /// call a function with the last `argc` values on the stack.
    fn call(&mut self, id: u16, argc: usize) -> Result<(), QalaError> {
        let args = self.pop_n(argc)?;
        if id >= STDLIB_FN_BASE {
            let does_io = |f: &stdlib::Builtin| EffectSet::io().is_subset_of(f.effect);
            if self.sealed && stdlib::by_id(id).is_some_and(does_io) {
                return Err(self.runtime_err("nothing can be read or printed"));
            }
            let held = self.held.len();
            self.held.extend(&args);
            let result = stdlib::dispatch(self, id, &args)?;
            self.held.truncate(held);
            return self.push(result);
        }
        if self.program.chunks.get(id as usize).is_none() {
            return Err(self.expected("a function"));
        }
        if self.frames.len() >= MAX_FRAMES {
            return Err(self.too_deep("calls", MAX_FRAMES));
        }
        self.frames.push(Frame {
            chunk: id as usize,
            ip: 0,
            base: self.stack.len(),
            locals: args,
        });
        Ok(())
    }

    fn too_deep(&self, what: &str, limit: usize) -> QalaError {
        self.runtime_err(&format!("stack overflow: {what} are {limit} deep"))
    }

    fn leave(&mut self) -> Result<StepOutcome, QalaError> {
        let result = self.pop()?;
        if let Some(frame) = self.frames.pop() {
            self.stack.truncate(frame.base);
        }
        self.push(result)?;
        if self.frames.is_empty() {
            let objects = self.heap.objects.iter().flatten();
            let open = objects.filter_map(open_file).collect();
            self.leaked(open);
            return Ok(StepOutcome::Halted);
        }
        Ok(StepOutcome::Ran)
    }

    /// call back into the program from a built-in, and wait for the answer.
    pub(crate) fn call_back(
        &mut self,
        function: Value,
        args: &[Value],
    ) -> Result<Value, QalaError> {
        let id = function
            .as_function()
            .ok_or_else(|| self.expected("a function"))?;
        if self.callbacks >= MAX_CALLBACKS {
            return Err(self.too_deep("callbacks", MAX_CALLBACKS));
        }
        for arg in args {
            self.push(*arg)?;
        }
        let depth = self.frames.len();
        self.call(id, args.len())?;
        self.callbacks += 1;
        while self.frames.len() > depth {
            self.dispatch()?;
        }
        self.callbacks -= 1;
        self.pop()
    }

    /// the method with this name, for a value that only has a type now.
    fn method(&self, receiver: Value, name: u16) -> Option<u16> {
        let frame = self.frames.last()?;
        let constants = &self.program.chunks.get(frame.chunk)?.constants;
        let ConstValue::Str(name) = constants.get(name as usize)? else {
            return None;
        };
        let of = match self.heap.get(receiver)? {
            HeapObject::Struct { id, .. } => &self.program.structs.get(*id as usize)?.name,
            HeapObject::Variant { id, .. } => &self.program.variant(*id)?.0,
            HeapObject::File { .. } => return stdlib::file_method(name),
            _ => return None,
        };
        // shortcut: this looks through every function; index them by type and
        // name when a program has enough of them to notice.
        let method = format!("{of}.{name}");
        let at = self.program.fn_names.iter().position(|f| *f == method);
        at.map(|id| id as u16)
    }

    // ---- showing values ----------------------------------------------------

    /// a value the way `println` shows it.
    pub(crate) fn text_of(&self, value: Value) -> String {
        self.text_up_to(value, MAX_TEXT)
    }

    /// strings are never cut, only the lists of things around them.
    fn text_up_to(&self, value: Value, limit: usize) -> String {
        enum Piece<'a> {
            Text(&'a str),
            Value(Value),
        }
        let mut out = String::new();
        let mut todo = vec![Piece::Value(value)];
        while let Some(piece) = todo.pop() {
            if out.len() > limit {
                out.push_str("...");
                break;
            }
            let value = match piece {
                Piece::Value(value) => value,
                Piece::Text(text) => {
                    out.push_str(text);
                    continue;
                }
            };
            let (open, values, close) = match self.heap.get(value) {
                Some(HeapObject::Str(s)) => {
                    out.push_str(s);
                    continue;
                }
                Some(HeapObject::File { path, .. }) => {
                    out.push_str(&format!("<file \"{path}\">"));
                    continue;
                }
                Some(HeapObject::Array(items)) => ("[", items, "]"),
                Some(HeapObject::Tuple(items)) => ("(", items, ")"),
                Some(HeapObject::Struct { id, fields }) => {
                    let info = self.program.structs.get(*id as usize);
                    out.push_str(info.map_or("?", |info| &info.name));
                    (" { ", fields, " }")
                }
                Some(HeapObject::Variant { id, holds }) => {
                    if let Some((of, name)) = self.program.variant(*id) {
                        out.push_str(&format!("{of}::{name}"));
                    }
                    if holds.is_empty() {
                        continue;
                    }
                    ("(", holds, ")")
                }
                Some(HeapObject::Int(_)) | None => {
                    out.push_str(&self.scalar_text(value));
                    continue;
                }
            };
            out.push_str(open);
            todo.push(Piece::Text(close));
            // whatever comes after that many is cut off anyway.
            for (n, value) in values.iter().take(limit).enumerate().rev() {
                todo.push(Piece::Value(*value));
                if n > 0 {
                    todo.push(Piece::Text(", "));
                }
            }
        }
        out
    }

    fn scalar_text(&self, value: Value) -> String {
        if let Some(n) = self.as_int(value) {
            return n.to_string();
        }
        if let Some(x) = value.as_f64() {
            return x.to_string();
        }
        if let Some(b) = value.as_bool() {
            return b.to_string();
        }
        if let Some(b) = value.as_byte() {
            return b.to_string();
        }
        match value.as_function() {
            Some(id) => format!("fn {}", self.program.fn_name(id)),
            None => "()".to_string(),
        }
    }

    /// the type a value has now. an enum's says which variant it is.
    pub(crate) fn type_name(&self, value: Value) -> String {
        let list = |values: &[Value]| {
            let names: Vec<String> = values.iter().map(|v| self.type_name(*v)).collect();
            names.join(", ")
        };
        let scalar = match self.heap.get(value) {
            Some(HeapObject::Str(_)) => "str",
            Some(HeapObject::File { .. }) => "FileHandle",
            Some(HeapObject::Array(items)) => {
                return format!("[{}]", list(&items[..items.len().min(1)]));
            }
            Some(HeapObject::Tuple(items)) => return format!("({})", list(items)),
            Some(HeapObject::Struct { id, .. }) => {
                let info = self.program.structs.get(*id as usize);
                info.map_or("?", |info| &info.name)
            }
            Some(HeapObject::Variant { id, .. }) => match self.program.variant(*id) {
                Some((of, name)) => return format!("{of}::{name}"),
                None => "?",
            },
            Some(HeapObject::Int(_)) => "i64",
            None if value.as_small_int().is_some() => "i64",
            None if value.as_f64().is_some() => "f64",
            None if value.as_bool().is_some() => "bool",
            None if value.as_byte().is_some() => "byte",
            None if value.as_function().is_some() => "fn",
            None => "void",
        };
        scalar.to_string()
    }

    /// a value and its type, for the REPL to print.
    pub fn render_value(&self, value: Value) -> (String, String) {
        (self.text_of(value), self.type_name(value))
    }

    /// where the program is and everything in it, for the playground.
    pub fn get_state(&self) -> VmState {
        // this runs on every step, and no screen has room for more.
        const LIMIT: usize = 1000;
        let show = |value: &Value| {
            let mut rendered = self.text_up_to(*value, LIMIT);
            if rendered.len() > LIMIT + 3 {
                rendered = rendered.chars().take(LIMIT).chain("...".chars()).collect();
            }
            StateValue {
                rendered,
                type_name: self.type_name(*value),
            }
        };
        let last = self.program.chunks.len().saturating_sub(1);
        let (chunk_index, ip) = match self.frames.last() {
            Some(frame) => (frame.chunk, frame.ip),
            None => (last, self.program.chunks.last().map_or(0, |c| c.code.len())),
        };
        let chunk = self.program.chunks.get(chunk_index);
        let mut variables: Vec<NamedValue> = Vec::new();
        if let (Some(frame), Some(chunk)) = (self.frames.last(), chunk) {
            for (value, local) in frame.locals.iter().zip(&chunk.locals) {
                let in_sight = (local.from..local.to).contains(&ip);
                if in_sight && !local.name.is_empty() && !value.is_unset() {
                    // a second `let x` hides the first.
                    variables.retain(|known| known.name != local.name);
                    variables.push(NamedValue {
                        name: local.name.clone(),
                        value: show(value),
                    });
                }
            }
        }
        VmState {
            chunk_index,
            ip,
            current_line: chunk
                .and_then(|chunk| chunk.source_lines.get(ip))
                .map_or(0, |line| *line as usize),
            stack: self.stack.iter().map(show).collect(),
            variables,
            console: self.console.clone(),
            leak_log: self.leak_log.clone(),
        }
    }

    // ---- the REPL ----------------------------------------------------------

    /// run one line and give back its value. every line that worked runs again
    /// before it, in one program, which is how a `let` is still there later.
    pub fn repl_eval(&mut self, line: &str) -> Result<Value, QalaError> {
        self.console.clear();
        let kind = classify_repl_line(line);
        let src = self.repl_source(line, kind);
        let program = compile_repl(&src)?;
        let entry = program.fn_names.iter().position(|name| name == REPL_ENTRY);
        let entry = entry.ok_or_else(|| self.runtime_err("the line has nothing to run"))?;
        let locals = &program.chunks[entry].locals;
        let answer = locals.iter().position(|local| local.name == REPL_ANSWER);

        self.frames = vec![Frame::new(entry)];
        self.program = program;
        self.src = src;
        self.stack.clear();
        self.held.clear();
        self.leak_log.clear();
        self.callbacks = 0;
        self.heap = Heap::new();
        let result = self.run_repl(answer);

        // drop what the earlier lines printed again, and keep what this one
        // did, even when it failed halfway.
        let printed = self.console.len();
        self.console.drain(..self.repl_printed.min(printed));
        let value = result?;
        self.repl_printed = printed;
        self.repl_history.push(line.to_string());
        Ok(value)
    }

    /// run the line's program, and read its answer out of `slot` before the
    /// variables are gone.
    fn run_repl(&mut self, slot: Option<usize>) -> Result<Value, QalaError> {
        let mut answer = Value::void();
        loop {
            if let ([frame], Some(slot)) = (self.frames.as_slice(), slot)
                && let Some(value) = frame.locals.get(slot)
                && !value.is_unset()
            {
                answer = *value;
            }
            if self.dispatch()? == StepOutcome::Halted {
                return Ok(answer);
            }
        }
    }

    fn repl_source(&self, line: &str, kind: ReplLine) -> String {
        let mut items = String::new();
        let mut body = String::new();
        for line in &self.repl_history {
            let to = match classify_repl_line(line) {
                ReplLine::Item => &mut items,
                ReplLine::Expression | ReplLine::Statement => &mut body,
            };
            to.push_str(line);
            to.push('\n');
        }
        match kind {
            ReplLine::Item => items.push_str(line),
            ReplLine::Statement => body.push_str(line),
            ReplLine::Expression => body.push_str(&format!("let {REPL_ANSWER} = {line}")),
        }
        format!("{items}\nfn {REPL_ENTRY}() {{\n{body}\n}}\n")
    }
}

const REPL_ENTRY: &str = "__repl_main";
const REPL_ANSWER: &str = "__repl_result";

fn compile_repl(src: &str) -> Result<Program, QalaError> {
    let tokens = crate::lexer::Lexer::tokenize(src)?;
    let ast = crate::parser::Parser::parse(&tokens)?;
    let (typed, errors, _) = crate::typechecker::check_program(&ast, src);
    let compiled = match errors.into_iter().next() {
        Some(error) => return Err(error),
        None => crate::codegen::compile_program(&typed, src),
    };
    compiled.map_err(|errors| {
        errors.into_iter().next().unwrap_or(QalaError::Runtime {
            span: Span::new(0, 0),
            message: "this line doesn't compile".to_string(),
        })
    })
}

#[derive(Clone, Copy)]
enum ReplLine {
    /// a `fn`, `struct`, `enum` or `interface`, which goes outside the function
    /// that everything else is in.
    Item,
    /// something with a value to show.
    Expression,
    Statement,
}

/// find out what a line is by parsing it. something that is neither an item nor
/// an expression counts as a statement, and gets its error when it is compiled.
fn classify_repl_line(line: &str) -> ReplLine {
    let parses = |src: &str| {
        let tokens = crate::lexer::Lexer::tokenize(src).ok();
        let ast = tokens.and_then(|tokens| crate::parser::Parser::parse(&tokens).ok());
        ast.is_some_and(|ast| !ast.is_empty())
    };
    if parses(&format!("fn f() {{ let x = {line}\n}}")) {
        ReplLine::Expression
    } else if parses(line) {
        ReplLine::Item
    } else {
        ReplLine::Statement
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::{Chunk, StructInfo};

    const PROGRAMS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/programs");

    fn vm(src: &str) -> Vm {
        let program = compile_repl(src).unwrap_or_else(|e| panic!("{}", e.message()));
        Vm::new(program, src.to_string())
    }

    fn run(src: &str) -> Vm {
        let mut vm = vm(src);
        vm.run().unwrap_or_else(|e| panic!("{}", e.message()));
        vm
    }

    #[test]
    fn bytecode_that_makes_no_sense_is_an_error_and_not_a_crash() {
        // a generator of its own, so that a failure happens again.
        let mut seed = 1u64;
        let mut below = |limit: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % limit
        };
        for _ in 0..30_000 {
            let mut chunk = Chunk::new();
            chunk.constants = vec![
                ConstValue::I64(i64::MAX),
                ConstValue::F64(0.5),
                ConstValue::Str("show".to_string()),
                ConstValue::Function(0),
                ConstValue::Function(STDLIB_FN_BASE + below(16) as u16),
                ConstValue::Bool(true),
                ConstValue::I64(3),
            ];
            for _ in 0..below(30) {
                let mut byte = below(u64::from(Opcode::Halt as u8) + 2) as u8;
                if below(3) == 0 {
                    byte = Opcode::Const as u8;
                }
                let op = Opcode::from_u8(byte);
                chunk.write_u8(byte, 1);
                if op == Some(Opcode::Call) && below(2) == 0 {
                    chunk.write_u16(STDLIB_FN_BASE + below(16) as u16, 1);
                    chunk.write_u8(below(4) as u8, 1);
                    continue;
                }
                for _ in 0..op.map_or(0, Opcode::operand_bytes) {
                    let operand = if below(12) == 0 { below(256) } else { below(7) };
                    chunk.write_u8(operand as u8, 1);
                }
            }
            let mut program = Program::new();
            program.structs.push(StructInfo {
                name: "Pair".to_string(),
                field_count: 2,
            });
            program.fn_names = vec!["Pair.show".to_string()];
            program.chunks.push(chunk);
            program.main = Some(0);
            program.disassemble();
            let mut vm = Vm::new(program, String::new());
            vm.fuel = 300;
            let _ = vm.run();
            vm.get_state();
        }
    }

    #[test]
    fn a_sweep_never_takes_something_the_program_still_needs() {
        let mut compared = 0;
        for entry in std::fs::read_dir(PROGRAMS).expect("a folder") {
            let path = entry.expect("a file").path();
            if path.extension().is_none_or(|e| e != "out") {
                continue;
            }
            let expected = std::fs::read_to_string(&path).expect("an output");
            let src = std::fs::read_to_string(path.with_extension("qala")).expect("a program");
            let Ok(program) = compile_repl(&src) else {
                continue;
            };
            let mut vm = Vm::new(program, src);
            vm.heap.eager = true;
            vm.open_file = |name| {
                let path = format!("{PROGRAMS}/{name}");
                std::fs::read_to_string(path).map_err(|e| e.to_string())
            };
            // the long ones would take minutes this way.
            vm.fuel = 100_000;
            if let Err(QalaError::ComptimeBudgetExceeded { .. }) = vm.run() {
                continue;
            }
            assert_eq!(vm.console.concat(), expected, "{}", path.display());
            compared += 1;
        }
        assert!(compared > 20, "only {compared} programs");
    }

    #[test]
    fn what_a_program_lets_go_of_is_used_again() {
        let vm = run("fn main() {
            for i in 0..200000 { let garbage = [\"{i}\", \"{i}\"] }
        }");
        assert!(vm.heap.objects.len() < 100_000, "{}", vm.heap.objects.len());
    }

    #[test]
    fn a_program_that_keeps_everything_is_stopped() {
        let mut vm = vm("fn main() { println(twice(\"0123456789abcdef\")) }
                         fn twice(s: str) -> str { twice(s + s) }");
        let error = vm.run().expect_err("memory ends");
        assert_eq!(error.message(), "out of memory: a program can use 64 MB");
    }

    #[test]
    fn a_value_that_holds_itself_can_be_shown_and_compared() {
        let vm = run("struct Node { next: [Node] }
            fn ring() -> Node {
                let node = Node { next: [] }
                push(node.next, node)
                push(node.next, node)
                return node
            }
            fn main() {
                let a = ring()
                println(\"{a}\")
                println(\"{a == a} {a == Node { next: [a] }}\")
            }");
        assert!(vm.console[0].ends_with("...\n"));
        assert_eq!(vm.console[1], "true false\n");
        let mut two = self::vm(
            "struct Node { next: [Node] }
            fn ring() -> Node {
                let node = Node { next: [] }
                push(node.next, node)
                push(node.next, node)
                return node
            }
            fn main() { println(\"{ring() == ring()}\") }",
        );
        let error = two.run().expect_err("there is no end to it");
        assert_eq!(error.message(), "these values are too big to compare");
    }

    #[test]
    fn a_file_that_is_never_closed_is_reported_once() {
        let left_open = run("fn main() is io { let f = open(\"notes.txt\") }");
        let message = "file handle for notes.txt dropped without close";
        assert_eq!(left_open.leaks(), [message]);
        let closed = run("fn main() is io {
            let f = open(\"a.txt\")
            defer close(f)
            let g = open(\"b.txt\")
            close(g)
        }");
        assert!(closed.leaks().is_empty());
    }

    // ---- stepping ----------------------------------------------------------

    /// the variables at the first step on each line, like `4: a=1 b=2`.
    fn variables(src: &str) -> Vec<String> {
        let mut vm = vm(src);
        let mut lines: Vec<String> = Vec::new();
        let mut last = 0;
        while vm.step().expect("runs") == StepOutcome::Ran {
            let state = vm.get_state();
            if state.current_line == last {
                continue;
            }
            last = state.current_line;
            let shown = |v: &NamedValue| format!(" {}={}", v.name, v.value.rendered);
            let variables: String = state.variables.iter().map(shown).collect();
            lines.push(format!("{last}:{variables}"));
        }
        lines
    }

    #[test]
    fn a_step_shows_the_variables_that_can_be_named_there() {
        let src = "fn main() {
                let a = 1
                if a == 1 {
                    let b = 2
                    let a = 3
                    println(\"{a}{b}\")
                }
                for i in 5..6 {
                    println(\"{i}\")
                }
                println(\"{a}\")
            }";
        let lines = variables(src);
        assert!(lines.contains(&"6: b=2 a=3".to_string()), "{lines:?}");
        assert!(lines.contains(&"9: a=1 i=5".to_string()), "{lines:?}");
        assert!(lines.contains(&"11: a=1".to_string()), "{lines:?}");
    }

    #[test]
    fn stepping_and_running_end_the_same() {
        let src = "fn main() { println(\"{map([1, 2], twice)}\") }
                   fn twice(n: i64) -> i64 { n * 2 }";
        let ran = run(src).get_state();
        let mut vm = vm(src);
        while vm.step().expect("runs") == StepOutcome::Ran {}
        let stepped = vm.get_state();
        assert_eq!(stepped.console, ["[2, 4]\n"]);
        assert_eq!(format!("{stepped:?}"), format!("{ran:?}"));
        assert_eq!(stepped.current_line, 0);
        // there is nothing left to do, and asking again changes nothing.
        assert_eq!(vm.step().ok(), Some(StepOutcome::Halted));
    }

    #[test]
    fn a_program_without_a_main_says_so() {
        let error = vm("fn helper() {}").run().expect_err("nothing to run");
        assert_eq!(error.message(), "there is no `main` function to run");
    }

    // ---- the REPL ----------------------------------------------------------

    /// type lines into a new REPL and return what each one shows.
    fn repl(lines: &[&str]) -> Vec<String> {
        let mut vm = Vm::new_repl();
        let show = |line: &&str| {
            let result = vm.repl_eval(line);
            let mut shown = vm.console.concat();
            shown.push_str(&match result {
                Ok(value) if value.is_void() => "-".to_string(),
                Ok(value) => vm.render_value(value).0,
                Err(error) => error.message(),
            });
            shown
        };
        lines.iter().map(show).collect()
    }

    #[test]
    fn a_repl_line_sees_the_ones_before_it() {
        assert_eq!(
            repl(&[
                "let x = 20",
                "fn double(n: i64) -> i64 is pure { n * 2 }",
                "double(x) + 2",
                "x",
            ]),
            ["-", "-", "42", "20"]
        );
    }

    #[test]
    fn a_repl_line_shows_only_its_own_output() {
        assert_eq!(
            repl(&["println(\"one\")", "println(\"two\")", "print(\"3\")"]),
            ["one\n-", "two\n-", "3-"]
        );
    }

    #[test]
    fn a_repl_line_that_fails_is_forgotten() {
        assert_eq!(
            repl(&["let x = 1", "let y = z", "1 / 0", "let = 3", "x"]),
            [
                "-",
                "undefined name `z`",
                "division by zero",
                "expected an identifier, found `=`",
                "1"
            ]
        );
    }

    #[test]
    fn the_repl_checks_effects_too() {
        assert_eq!(
            repl(&["fn quiet() is pure { println(\"hi\") }"]),
            ["pure function `quiet` calls io function `println`"]
        );
    }
}
