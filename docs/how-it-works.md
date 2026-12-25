# How Qala works

A program goes through a lexer, a parser and a type checker, and comes out as a
tree where every expression has a type. Two backends read that tree. One writes
bytecode for a small virtual machine, and the other writes ARM64 assembly. This
page is about the four parts that aren't obvious from reading the code.

## How the compiler knows what a function does

There are three effects. `io` prints or touches a file, `alloc` grows or shrinks
an array somebody else can see, and `panic` stops the program with `assert`. A
function with none of them is pure.

While the type checker goes through a function, it writes down every call the
function makes. The effect pass (`effects.rs`) then goes round that list and
gives each function the effects of whatever it calls, until a whole round
changes nothing.

An effect moves up one call per round. `tests/programs/long_chains.qala` has
sixteen functions that call each other in a line, with a `println` at the
bottom, so it can take sixteen rounds before the first one knows that it prints.
The loop always ends, because every round but the last gives some function an
effect it didn't have, and there are only three to give.

After that, each function that wrote `is pure` or `is io` is held to it. Every
call it makes has to fit in what it said. When one doesn't, the shortest way down
to the cause goes into the error.

Functions can be passed around too, and then there's no name to look up at the
call. So a function type has a place for effects. `fn(i64) -> i64 is io` is a
function that may print. A type written without the `is` gets the worst answer,
and calling what's in it counts as doing everything. That goes for parameters,
struct fields, enums, arrays and the methods of an interface. `map`, `filter` and
`reduce` call what they're given, so they do whatever it does.

## Why a `defer` is compiled more than once

A scope can end in several ways. It can run to its last line, hit a `return`,
leave a loop with `break`, or come out early at a `?`. The compiler knows all of
them, so it puts the deferred code in front of each one. Nothing has to be
remembered while the program runs, and a scope without a `defer` costs nothing.

The part that's easy to get wrong is names. A `defer close(f)` means the `f` that
was there when it was written. If an inner block has its own `f` and returns, the
deferred code still has to close the outer one, so it's compiled with the names
it saw at the start.

## What a value looks like in memory

Every value on the stack takes eight bytes. A float needs all of them. Everything
else hides in the floats that aren't numbers. A 64-bit float with all its
exponent bits set is "not a number" whatever the rest says, which leaves room for
three bits that name the kind and 48 bits for the value.

```
0 11111111111 1 010 ................................................
  \___ NaN ____/ kind \____________ 48 bits of value ______________/
```

Bools, bytes and integers up to 48 bits fit in there. Bigger integers, strings,
arrays and structs live on the heap, and the 48 bits say where. When the heap has
grown enough, the machine marks everything the stack can still reach and frees
the rest.

## What the ARM64 backend leaves out

It takes functions, `if`, loops and arithmetic on integers and bools, and it can
print them. For strings as values, floats, arrays, structs, enums, `match` and
`defer` it stops with an error that names the part it can't do.

What it does take behaves the same as on the virtual machine. Overflow and
division by zero print the same message and exit with the same code. The one
difference is recursion. The virtual machine stops with an error at 1,024 calls
inside each other, and the assembly keeps going until the stack is full and then
crashes. `verify.sh` builds every program in `tests/programs` that the
backend can take, runs it under QEMU, and holds it to the same output file as the
virtual machine. `cargo run --example agree` does it with random programs.
