//! runs every program in `tests/programs` and compares everything it prints.
//!
//! `NAME.out` is the whole of stdout and `NAME.err` the whole of stderr. a
//! missing file means that stream has to stay empty. the exit code is 1 when
//! `NAME.err` holds an `error:` line and 0 otherwise.

use std::path::Path;
use std::process::Command;

#[test]
fn every_program_prints_what_its_files_say() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/programs");
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .expect("tests/programs")
        .filter_map(|entry| {
            let name = entry.expect("a directory entry").file_name();
            Some(name.to_str()?.strip_suffix(".qala")?.to_string())
        })
        .collect();
    names.sort();
    assert!(!names.is_empty(), "no programs in {}", dir.display());

    let mut failures = String::new();
    for name in &names {
        // run from inside the folder, so an error names `x.qala` and no path.
        let run = Command::new(env!("CARGO_BIN_EXE_qala"))
            .arg("run")
            .arg(format!("{name}.qala"))
            .current_dir(&dir)
            .output()
            .expect("the qala binary runs");
        let wanted = |ext: &str| {
            std::fs::read_to_string(dir.join(format!("{name}.{ext}")))
                .unwrap_or_default()
                .replace("\r\n", "\n")
        };
        let (out, err) = (wanted("out"), wanted("err"));
        let code = i32::from(err.lines().any(|line| line.starts_with("error:")));
        for (what, want, got) in [
            ("stdout", out, String::from_utf8_lossy(&run.stdout).into()),
            ("stderr", err, String::from_utf8_lossy(&run.stderr).into()),
            (
                "exit code",
                format!("{:?}", Some(code)),
                format!("{:?}", run.status.code()),
            ),
        ] {
            if want != got {
                failures += &format!("--- {name}: {what} should be\n{want}\n--- but is\n{got}\n");
            }
        }
    }
    assert!(failures.is_empty(), "\n{failures}");
}
