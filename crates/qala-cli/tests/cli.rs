//! the command line from the outside: what each command writes, and where.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

/// a program in a folder of its own, so that tests can run side by side.
fn program(test: &str, source: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(test);
    std::fs::create_dir_all(&dir).expect("a folder");
    let path = dir.join("main.qala");
    std::fs::write(&path, source).expect("a program");
    path
}

fn qala(args: &[&str], file: &Path) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_qala"));
    let output = command.args(args).arg(file).output();
    output.expect("the qala binary runs")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[test]
fn check_says_what_is_wrong_and_runs_nothing() {
    let good = qala(
        &["check"],
        &program("check_good", "fn main() { println(\"hi\") }"),
    );
    assert!(good.status.success());
    assert_eq!(text(&good.stdout) + &text(&good.stderr), "");

    let path = program("check_bad", "fn main() { let _: i64 = \"no\" }");
    let bad = qala(&["check"], &path);
    assert_eq!(bad.status.code(), Some(1));
    let start = format!(
        "error: expected i64, found str\n  --> {}:1:26\n",
        path.display()
    );
    assert!(text(&bad.stderr).starts_with(&start), "{bad:?}");
}

#[test]
fn a_file_that_is_not_there_is_an_error() {
    let output = qala(&["run"], Path::new("no_such.qala"));
    assert_eq!(output.status.code(), Some(1));
    assert!(text(&output.stderr).starts_with("error: cannot read 'no_such.qala': "));
}

#[test]
fn build_writes_the_bytecode_or_the_assembly() {
    let path = program("build", "fn main() { println(\"{1 + 2}\") }");
    assert!(qala(&["build"], &path).status.success());
    let listing = std::fs::read_to_string(path.with_extension("qbc")).expect("a listing");
    assert!(listing.contains("CALL              println/1"), "{listing}");

    let elsewhere = path.with_file_name("other.asm");
    let output = elsewhere.display().to_string();
    let args = ["build", "--target", "arm64", "-o", &output];
    assert!(qala(&args, &path).status.success());
    let assembly = std::fs::read_to_string(&elsewhere).expect("assembly");
    assert!(assembly.contains("bl      printf"), "{assembly}");
}

#[test]
fn build_names_what_arm64_can_not_do() {
    let path = program("build_arm64", "fn main() { let _ = 1.5 }");
    let output = qala(&["build", "--target", "arm64"], &path);
    assert_eq!(output.status.code(), Some(1));
    assert!(text(&output.stderr).contains("the arm64 backend doesn't support floats yet"));
    assert!(!path.with_extension("s").exists());
}

#[test]
fn output_does_not_wait_for_the_end_of_the_program() {
    let path = program("endless", "fn main() { println(\"on\") while true { } }");
    let mut child = Command::new(env!("CARGO_BIN_EXE_qala"))
        .arg("run")
        .arg(&path)
        .stdout(Stdio::piped())
        .spawn()
        .expect("the qala binary runs");
    let mut line = String::new();
    let stdout = child.stdout.take().expect("its output");
    let read = BufReader::new(stdout).read_line(&mut line);
    child.kill().expect("it is still running");
    child.wait().expect("it ends");
    assert_eq!(read.ok(), Some(3));
    assert_eq!(line, "on\n");
}

#[test]
fn the_repl_shows_what_a_line_prints_and_goes_on_after_an_error() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_qala"))
        .arg("repl")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the qala binary runs");
    let mut stdin = child.stdin.take().expect("its input");
    let lines = b"let x = 2\nprintln(\"x is {x}\")\n1 / 0\nx * 3\n:quit\nx\n";
    stdin.write_all(lines).expect("it reads");
    drop(stdin);
    let output = child.wait_with_output().expect("it ends");
    assert_eq!(text(&output.stdout), "x is 2\n6 : i64\n");
    assert_eq!(text(&output.stderr), "error: division by zero\n");
}

#[test]
fn the_playground_examples_run() {
    let examples = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../playground/public/examples"
    );
    let mut count = 0;
    for entry in std::fs::read_dir(examples).expect("the examples") {
        let path = entry.expect("a file").path();
        let output = qala(&["run"], &path);
        // this one has the mistake that the page opens with.
        if path.ends_with("stray-log.qala") {
            assert!(text(&output.stderr).contains("tax -> note -> println"));
            continue;
        }
        assert!(output.status.success(), "{}: {output:?}", path.display());
        assert!(!output.stdout.is_empty(), "{}", path.display());
        count += 1;
    }
    assert!(count > 3);
}
