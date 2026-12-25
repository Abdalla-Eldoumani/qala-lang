//! errors and warnings the way people see them. [`Diagnostic::render`] draws the
//! source line with the mistake underlined, and [`Diagnostic::to_monaco`] hands
//! the same thing to the playground as data.

use crate::errors::QalaError;
use crate::span::{LineIndex, Span};
use crate::typechecker::QalaWarning;

/// is this diagnostic an error (compilation-blocking) or a warning
/// (informational; never blocks codegen)?
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Severity {
    /// a hard fault: the typechecker produced a [`QalaError`] and codegen
    /// will not run.
    Error,
    /// a soft fault: the typechecker produced a [`QalaWarning`]; codegen
    /// still runs.
    Warning,
}

/// one error or warning, ready to show.
#[derive(Debug, Clone)]
pub struct Diagnostic {
    pub severity: Severity,
    /// a warning's name (`unused_var`, `shadowed_var`), which is also what
    /// `// qala: allow(...)` takes. `None` for errors.
    pub category: Option<String>,
    pub message: String,
    pub primary_span: Span,
    /// facts about the program, shown as `= note:` lines.
    pub notes: Vec<String>,
    /// things to try, shown as `= hint:` lines after the notes.
    pub hints: Vec<String>,
}

/// a diagnostic as data, for the playground. lines and columns start at 1 and
/// the end is one past the last character. columns count UTF-16 units, because
/// that is how a browser counts text.
#[derive(Debug, Clone, serde::Serialize)]
pub struct MonacoDiagnostic {
    pub line: u32,
    pub column: u32,
    pub end_line: u32,
    pub end_column: u32,
    /// 1 for an error, 0 for a warning.
    pub severity: u8,
    pub message: String,
    pub category: Option<String>,
    pub notes: Vec<String>,
    pub hint: Option<String>,
    /// what [`Diagnostic::render`] draws.
    pub rendered: String,
}

impl Diagnostic {
    /// the diagnostic as text:
    ///
    /// ```text
    /// error: pure function `area` calls io function `println`
    ///   --> main.qala:2:5
    ///    |
    /// 2  |       println("hi")
    ///    |       ^^^^^^^^^^^^^
    ///    |
    ///    = note: ...
    ///    = hint: ...
    /// ```
    ///
    /// an empty `file` leaves the name out.
    pub fn render(&self, file: &str, src: &str) -> String {
        let (line, column) = LineIndex::new(src).location(src, self.primary_span.start as usize);
        let line_text = src.lines().nth(line - 1).unwrap_or("");
        let header = match self.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
        };
        let colon = if file.is_empty() { "" } else { ":" };

        // a tab stays a tab, so the marks land under the text above them.
        let pad: String = line_text
            .chars()
            .take(column - 1)
            .map(|c| if c == '\t' { '\t' } else { ' ' })
            .collect();
        let left_on_line = line_text.chars().skip(column - 1).count();
        let marked = src
            .get(self.primary_span.start as usize..self.primary_span.end())
            .unwrap_or("");
        let marks = "^".repeat(marked.chars().count().clamp(1, left_on_line.max(1)));

        let mut out = format!("{header}: {}\n", self.message);
        out += &format!("  --> {file}{colon}{line}:{column}\n");
        out += "   |\n";
        out += &format!("{line:<3}|   {line_text}\n");
        out += &format!("   |   {pad}{marks}\n");
        out += "   |\n";
        if marked.trim_end().contains('\n') {
            out += "   = note: spans multiple lines\n";
        }
        for note in &self.notes {
            out += &format!("   = note: {note}\n");
        }
        for hint in &self.hints {
            out += &format!("   = hint: {hint}\n");
        }
        out
    }

    pub fn to_monaco(&self, src: &str) -> MonacoDiagnostic {
        let lines = LineIndex::new(src);
        let (line, column) = lines.location_utf16(src, self.primary_span.start as usize);
        let (end_line, end_column) = lines.location_utf16(src, self.primary_span.end());
        MonacoDiagnostic {
            line: line as u32,
            column: column as u32,
            end_line: end_line as u32,
            end_column: end_column as u32,
            severity: match self.severity {
                Severity::Error => 1,
                Severity::Warning => 0,
            },
            message: self.message.clone(),
            category: self.category.clone(),
            notes: self.notes.clone(),
            hint: (!self.hints.is_empty()).then(|| self.hints.join("\n")),
            rendered: self.render("", src),
        }
    }
}

/// `helper -> log -> println`, with the middle left out when it gets long.
fn arrows(chain: &[String]) -> String {
    if chain.len() <= 6 {
        return chain.join(" -> ");
    }
    let (start, end) = (&chain[..3], &chain[chain.len() - 2..]);
    let skipped = chain.len() - 5;
    format!(
        "{} -> ({skipped} more) -> {}",
        start.join(" -> "),
        end.join(" -> ")
    )
}

impl From<QalaError> for Diagnostic {
    fn from(err: QalaError) -> Self {
        let message = err.message();
        let primary_span = err.span();
        let mut notes: Vec<String> = Vec::new();
        let mut hints: Vec<String> = Vec::new();
        match &err {
            QalaError::EffectViolation {
                caller_effect: caller,
                callee_effect: callee,
                chain,
                ..
            } => {
                if !chain.is_empty() {
                    notes.push(format!("it gets there through {}", arrows(chain)));
                }
                if caller.is_pure() {
                    notes.push(format!(
                        "pure functions cannot call functions with {callee} effects"
                    ));
                    hints.push(format!(
                        "remove the `is {caller}` annotation, or refactor to remove the {callee} call"
                    ));
                } else {
                    let missing = callee.minus(*caller);
                    notes.push(format!("`is {caller}` doesn't cover {missing}"));
                    hints.push(format!(
                        "write `is {}`, or take the {missing} call out",
                        caller.union(*callee)
                    ));
                }
            }
            QalaError::UnknownEffect {
                caller_effect,
                callee_type,
                ..
            } => {
                notes.push("so it counts as doing everything".to_string());
                hints.push(format!(
                    "write what it can do: `{callee_type} is {caller_effect}`"
                ));
            }
            QalaError::EffectMismatch {
                does,
                is_argument,
                chain,
                ..
            } => {
                if does.is_none() {
                    notes.push("so it counts as doing everything".to_string());
                }
                if !chain.is_empty() {
                    let how = match is_argument {
                        true => "it is called with",
                        false => "it gets there through",
                    };
                    notes.push(format!("{how} {}", arrows(chain)));
                }
            }
            QalaError::ComptimeEffectViolation { .. } => {
                notes.push(
                    "`comptime` runs while the program compiles, so it can only call pure functions"
                        .to_string(),
                );
            }
            QalaError::NonExhaustiveMatch { missing, .. } if !missing.is_empty() => {
                notes.push(format!("add an arm for: {}", missing.join(", ")));
            }
            QalaError::InterfaceNotSatisfied {
                missing,
                mismatched,
                ..
            } => {
                // typechecker pre-sorts both lists; render in that order.
                for name in missing {
                    notes.push(format!("missing method `{name}`"));
                }
                for (method, expected, found) in mismatched {
                    notes.push(format!(
                        "method `{method}` has signature {found}, expected {expected}"
                    ));
                }
            }
            QalaError::RecursiveStructByValue { path, .. } => {
                notes.push(format!("cycle path: {}", path.join(" -> ")));
            }
            QalaError::RedundantQuestionOperator { .. } => {
                hints.push(
                    "change the function's return type to a compatible Result/Option, or handle the error explicitly"
                        .to_string(),
                );
            }
            // the message says enough by itself.
            _ => {}
        }
        Diagnostic {
            severity: Severity::Error,
            category: None,
            message,
            primary_span,
            notes,
            hints,
        }
    }
}

impl From<&QalaWarning> for Diagnostic {
    fn from(w: &QalaWarning) -> Self {
        let notes = w.note.as_ref().map_or_else(Vec::new, |n| vec![n.clone()]);
        Diagnostic {
            severity: Severity::Warning,
            category: Some(w.category.clone()),
            message: w.message.clone(),
            primary_span: w.span,
            notes,
            hints: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexer::Lexer;
    use crate::parser::Parser;
    use crate::typechecker::check_program;

    /// the first thing the compiler has to say about a program.
    fn first(src: &str) -> Diagnostic {
        let ast = Parser::parse(&Lexer::tokenize(src).expect("lexes")).expect("parses");
        let (_, errors, warnings) = check_program(&ast, src);
        let errors = errors.into_iter().map(Diagnostic::from);
        let mut all = errors.chain(warnings.iter().map(Diagnostic::from));
        all.next().expect("something to say")
    }

    fn at(start: usize, len: usize) -> Diagnostic {
        Diagnostic {
            severity: Severity::Error,
            category: None,
            message: "no".to_string(),
            primary_span: Span::new(start, len),
            notes: Vec::new(),
            hints: Vec::new(),
        }
    }

    #[test]
    fn an_effect_error_says_how_the_effect_got_there() {
        let src = "fn main() is pure { a() }
fn a() { b() }
fn b() { c() }
fn c() { d() }
fn d() { e() }
fn e() { f() }
fn f() { println(\"hi\") }";
        assert_eq!(
            first(src).render("main.qala", src),
            "error: pure function `main` calls io function `a`
  --> main.qala:1:21
   |
1  |   fn main() is pure { a() }
   |                       ^^^
   |
   = note: it gets there through a -> b -> c -> (2 more) -> f -> println
   = note: pure functions cannot call functions with io effects
   = hint: remove the `is pure` annotation, or refactor to remove the io call
"
        );
    }

    #[test]
    fn the_marks_sit_under_the_text_they_are_about() {
        let marked = |src: &str, start: usize, len: usize| {
            let rendered = at(start, len).render("", src);
            let lines: Vec<&str> = rendered.lines().collect();
            [
                lines[1].to_string(),
                lines[3].to_string(),
                lines[4].to_string(),
            ]
        };
        assert_eq!(
            marked("one\n\ttwo", 5, 3),
            ["  --> 2:2", "2  |   \ttwo", "   |   \t^^^"]
        );
        // one mark per character, however many bytes it takes.
        assert_eq!(
            marked("a = \"\u{e9}\u{e9}\"", 4, 6),
            [
                "  --> 1:5",
                "1  |   a = \"\u{e9}\u{e9}\"",
                "   |       ^^^^"
            ]
        );
        // a span can go on into the next line, and the marks can't.
        let two_lines = at(0, 9).render("", "one\ntwo three");
        assert!(two_lines.contains("   |   ^^^\n"), "{two_lines}");
        assert!(two_lines.ends_with("   = note: spans multiple lines\n"));
        // the end of a file has no text to mark.
        assert!(at(3, 1).render("", "one").contains("   |      ^\n"));
    }

    #[test]
    fn the_playground_counts_columns_the_way_a_browser_does() {
        // two units for the emoji, one for the letter with an accent.
        let src = "x\n\u{1f600}\u{e9} bad";
        let monaco = at(src.len() - 3, 3).to_monaco(src);
        assert_eq!((monaco.line, monaco.column), (2, 5));
        assert_eq!((monaco.end_line, monaco.end_column), (2, 8));
        assert_eq!(monaco.rendered, at(src.len() - 3, 3).render("", src));
    }

    /// one of each kind, exactly as they look in a terminal.
    #[test]
    fn diagnostics_match_the_snapshot() {
        let rendered: Vec<String> = [
            "fn f() -> i64 { return \"x\" }",
            "enum Shape { Circle(i64), Rect(i64), Triangle(i64) }
fn f(s: Shape) -> i64 { match s { Circle(r) => r, Rect(w) => w } }",
            "fn f() is pure { println(\"hi\") }",
            "fn main() is io {
  let x = 1
  println(\"hi\")
}",
        ]
        .into_iter()
        .map(|src| first(src).render("", src))
        .collect();
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/snapshots/diagnostics_basic.txt"
        );
        let expected = std::fs::read_to_string(path).expect("a snapshot");
        assert_eq!(rendered.join("\n===\n"), expected.replace("\r\n", "\n"));
    }
}
