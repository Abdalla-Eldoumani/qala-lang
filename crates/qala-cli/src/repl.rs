//! `qala repl`: each line runs on a VM that remembers the ones before it.

use std::borrow::Cow;
use std::io::IsTerminal;
use std::path::PathBuf;

use qala_compiler::vm::Vm;
use reedline::{FileBackedHistory, Prompt, PromptEditMode, PromptHistorySearch, Reedline, Signal};

/// `qala> `. reedline's own prompt is the working directory and a clock.
struct QalaPrompt;

impl Prompt for QalaPrompt {
    fn render_prompt_left(&self) -> Cow<'_, str> {
        "qala".into()
    }
    fn render_prompt_right(&self) -> Cow<'_, str> {
        "".into()
    }
    fn render_prompt_indicator(&self, _mode: PromptEditMode) -> Cow<'_, str> {
        "> ".into()
    }
    fn render_prompt_multiline_indicator(&self) -> Cow<'_, str> {
        "    > ".into()
    }
    fn render_prompt_history_search_indicator(&self, search: PromptHistorySearch) -> Cow<'_, str> {
        format!("(search: {}) ", search.term).into()
    }
}

/// run one line and show what it printed and what it came to. false when the
/// line asks to leave.
fn answer(vm: &mut Vm, line: &str) -> bool {
    let line = line.trim();
    if line.is_empty() {
        return true;
    }
    if line == ":quit" || line == ":q" {
        return false;
    }
    let result = vm.repl_eval(line);
    let output = vm.take_output().concat();
    print!("{output}");
    if !output.is_empty() && !output.ends_with('\n') {
        println!();
    }
    match result {
        Ok(value) => {
            let (rendered, type_name) = vm.render_value(value);
            if type_name != "void" {
                println!("{rendered} : {type_name}");
            }
        }
        // the line is right above, so the message is enough.
        Err(err) => eprintln!("error: {}", err.message()),
    }
    true
}

/// run the interactive qala REPL. returns the process exit code.
pub fn run_repl() -> std::process::ExitCode {
    let mut vm = Vm::new_repl();
    vm.open_file = crate::commands::open_file;

    // lines from a pipe or a file have nobody to edit them.
    if !std::io::stdin().is_terminal() {
        let mut lines = std::io::stdin().lines().map_while(Result::ok);
        while lines.next().is_some_and(|line| answer(&mut vm, &line)) {}
        return std::process::ExitCode::SUCCESS;
    }

    // file-backed history under the user's home dir; an in-memory history
    // is the fallback if the path cannot be opened.
    let history = history_path()
        .and_then(|p| FileBackedHistory::with_file(500, p).ok())
        .map(Box::new);

    let mut editor = match history {
        Some(h) => Reedline::create().with_history(h),
        None => Reedline::create(),
    };

    println!(
        "qala {} repl -- type a line, ctrl-d to exit",
        env!("CARGO_PKG_VERSION")
    );

    loop {
        match editor.read_line(&QalaPrompt) {
            Ok(Signal::Success(line)) => {
                if !answer(&mut vm, &line) {
                    break;
                }
            }
            // ctrl-d ends the session cleanly.
            Ok(Signal::CtrlD) => break,
            // ctrl-c abandons the current line, keeps the session.
            Ok(Signal::CtrlC) => continue,
            // any other signal: end the session.
            Ok(_) => break,
            // a reedline IO error: report and exit non-zero.
            Err(e) => {
                eprintln!("repl error: {e}");
                return std::process::ExitCode::from(1);
            }
        }
    }
    std::process::ExitCode::SUCCESS
}

/// locate the REPL history file: `.qala_history` under the user's home
/// directory. tries `HOME`, then `USERPROFILE` for Windows. returns `None`
/// when no home directory is found -- the caller falls back to in-memory
/// history rather than failing the REPL.
fn history_path() -> Option<PathBuf> {
    std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .ok()
        .map(|home| PathBuf::from(home).join(".qala_history"))
}
