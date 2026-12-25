# Qala standard library reference

Qala has fifteen built-in functions. They are written in Rust, not in Qala,
and the VM dispatches them directly. You do not import them. They are in scope
everywhere.

Each entry below gives the function's signature, its effect, what it does, and
a short example you can run. The effects are in one table with the code, in
`crates/qala-compiler/src/stdlib.rs`.

## a note on effects

Every function carries one of the four effects: `pure`, `io`, `alloc`, or
`panic`. The effect is part of the function's contract. A `pure` function that
calls an `io` function is a compile error. See the effects section of the
language guide for what each effect means.

Three functions need a footnote. `map`, `filter`, and `reduce` say `pure`, and
that's what they do themselves. They also call the function you give them, so
they do whatever it does. Pass `map` a function that prints and the `map` call is
`io`, and a pure function can't make it.

## a note on files

From the command line, `open` reads the file. In a browser there's nothing to
read, so it hands you an empty one.

`open` always gives you a handle. If the file isn't there, `read_all` returns an
`Err` that says so, and so does reading a file you already closed. There's no way
to write a file yet.

## the fifteen functions

### print

```
print(str) -> void    is io
```

Print the string. No newline at the end.

```
fn main() is io {
    print("one ")
    print("line")
}
// console: one line
```

### println

```
println(str) -> void    is io
```

Print the string and a newline.

```
fn main() is io {
    println("first")
    println("second")
}
// console:
// first
// second
```

### sqrt

```
sqrt(f64) -> f64    is pure
```

The square root of an `f64`.

```
fn hypotenuse(a: f64, b: f64) -> f64 is pure {
    return sqrt(a * a + b * b)
}
```

### abs

```
abs(i64) -> i64    is pure
abs(f64) -> f64    is pure
```

Absolute value. `abs` is generic over the number types. It returns the same
type you passed in: `abs(-3)` gives an `i64`, `abs(-1.5)` gives an `f64`.

```
fn main() is io {
    println("{abs(-3)}")     // 3
    println("{abs(-1.5)}")   // 1.5
}
```

### assert

```
assert(bool) -> void    is panic
```

Check a condition. A `false` argument is a runtime error that stops the
program. This is the only built-in with the `panic` effect.

```
fn main() is panic {
    assert(2 + 2 == 4)
}
```

### len

```
len([T]) -> i64    is pure
```

The element count of an array, or the character count of a string. `len` is
generic: it works on any array element type and on strings.

```
fn main() is io {
    let xs = [10, 20, 30]
    println("{len(xs)}")        // 3
    println("{len("qala")}")    // 4
}
```

### push

```
push([T], T) -> void    is alloc
```

Append a value to an array. Everyone who holds the array sees it grow, so `push`
carries the `alloc` effect. It is generic over the element type.

```
fn build() -> [i64] is alloc {
    let xs = [1, 2]
    push(xs, 3)
    return xs
}
```

### pop

```
pop([T]) -> Option<T>    is alloc
```

Remove the last element of an array and return it as `Option<T>`. An empty array
gives `None`. Like `push`, it changes the array for everyone who holds it and
carries `alloc`.

```
fn drop_last() -> Option<i64> is alloc {
    let xs = [1, 2, 3]
    return pop(xs)
}
```

### type_of

```
type_of(T) -> str    is pure
```

The runtime type name of a value, as a string. Useful while learning or
debugging. It is generic: it accepts a value of any type.

```
fn main() is io {
    println(type_of(42))      // i64
    println(type_of("hi"))    // str
    println(type_of(true))    // bool
}
```

### open

```
open(str) -> FileHandle    is io
```

Open a file handle for the given path. See the note on files above for
what happens when it isn't there.

```
fn main() is io {
    let f = open("data.txt")
    defer close(f)
}
```

### close

```
close(FileHandle) -> void    is io
```

Mark a file handle closed. Pair it with `open` using `defer` so the handle is
closed on every exit path. The type checker warns if you `open` a handle in a
scope with no matching `defer close`.

```
fn read(path: str) is io {
    let f = open(path)
    defer close(f)
}
```

### map

```
map([T], fn(T) -> U) -> [U]    is pure
```

Apply a callback to each element of an array and collect the results into a new
array. Generic over both the input and output element types. `map` inherits the
callback's effect: a pure callback keeps the call pure, an `io` callback makes
the call `io`.

```
fn double(x: i64) -> i64 is pure { return x * 2 }

fn main() is io {
    let doubled = map([1, 2, 3], double)
    for n in doubled {
        println("{n}")        // 2, 4, 6
    }
}
```

### filter

```
filter([T], fn(T) -> bool) -> [T]    is pure
```

Keep the elements of an array for which the callback returns `true`. The result
is a new array of the same element type. Like `map`, `filter` inherits the
callback's effect.

```
fn is_even(x: i64) -> bool is pure { return x % 2 == 0 }

fn main() is io {
    let evens = filter([1, 2, 3, 4], is_even)
    for n in evens {
        println("{n}")        // 2, 4
    }
}
```

### reduce

```
reduce([T], U, fn(U, T) -> U) -> U    is pure
```

Fold an array into a single value. You give a starting value and a callback;
the callback combines the running total with each element. Like `map` and
`filter`, `reduce` inherits the callback's effect.

```
fn add(total: i64, x: i64) -> i64 is pure { return total + x }

fn main() is io {
    let sum = reduce([1, 2, 3, 4], 0, add)
    println("{sum}")          // 10
}
```

### read_all

```
FileHandle.read_all() -> Result<str, str>    is io
```

Read a file handle's full content. This is the only one that is a method: you
call it on a `FileHandle` value with method syntax, `f.read_all()`. It returns a
`Result`, so you can use `?` to pass a read error on. In the browser every file
is empty and the call returns `Ok("")`.

```
fn process(path: str) -> Result<str, str> is io {
    let f = open(path)
    defer close(f)
    let content = f.read_all()?
    return Ok(content)
}
```
