import { HighlightStyle, indentService, StreamLanguage, syntaxHighlighting } from "@codemirror/language";
import { tags } from "@lezer/highlight";

// The reserved words in crates/qala-compiler/src/token.rs. Ok, Err, println and the
// like are ordinary names to the lexer, so they stay plain here too.
const KEYWORDS = new Set([
  "fn", "let", "mut", "if", "else", "while", "for", "in", "return", "break", "continue", "defer", "match",
  "struct", "enum", "interface", "comptime", "is", "pure", "io", "alloc", "panic", "or", "self",
]);
const TYPES = new Set(["i64", "f64", "bool", "str", "byte", "void"]);

interface State {
  // How many braces deep inside each open string, so "{name}" reads as code.
  strings: number[];
  text: boolean;
}

const language = StreamLanguage.define<State>({
  startState: () => ({ strings: [], text: false }),
  copyState: (s) => ({ strings: [...s.strings], text: s.text }),
  token(stream, state) {
    if (state.text) {
      if (stream.eat("\"")) {
        state.text = false;
        return "string";
      }
      if (stream.eat("{")) {
        state.text = false;
        state.strings.push(0);
        return "bracket";
      }
      if (stream.eat("\\")) stream.next();
      else stream.eatWhile(/[^"{\\]/);
      return "string";
    }
    if (stream.eatSpace()) return null;
    if (stream.match("//")) {
      stream.skipToEnd();
      return "comment";
    }
    if (stream.eat("\"")) {
      state.text = true;
      return "string";
    }
    if (stream.match(/^\d[\w.]*/)) return "number";
    const word = stream.match(/^[A-Za-z_]\w*/);
    if (word && typeof word !== "boolean") {
      if (KEYWORDS.has(word[0])) return "keyword";
      if (TYPES.has(word[0])) return "typeName";
      if (word[0] === "true" || word[0] === "false") return "number";
      return "variableName";
    }
    const depth = state.strings.length - 1;
    const next = stream.next();
    if (next === "{" && depth >= 0) state.strings[depth]++;
    if (next === "}" && depth >= 0) {
      if (state.strings[depth] === 0) {
        state.strings.pop();
        state.text = true;
      } else state.strings[depth]--;
    }
    return /[{}()[\]]/.test(next ?? "") ? "bracket" : "operator";
  },
  languageData: { commentTokens: { line: "//" }, closeBrackets: { brackets: ["(", "[", "{", "\""] }, indentOnInput: /^\s*\}$/ },
});

// One level in after an opening brace, one level out for a closing one.
const indent = indentService.of((context, pos) => {
  const { doc } = context.state;
  const line = doc.lineAt(pos);
  const before = context.simulatedBreak !== null
    ? context.lineAt(pos, -1).text
    : line.number > 1 ? doc.line(line.number - 1).text : "";
  const opens = /[{([]\s*$/.test(before) ? context.unit : 0;
  const closes = /^\s*[})\]]/.test(context.textAfterPos(pos, 1)) ? context.unit : 0;
  return Math.max(context.countColumn(/^\s*/.exec(before)![0]) + opens - closes, 0);
});

const colours = HighlightStyle.define([
  { tag: tags.keyword, class: "code-keyword" },
  { tag: tags.typeName, class: "code-type" },
  { tag: tags.string, class: "code-string" },
  { tag: tags.number, class: "code-string" },
  { tag: tags.comment, class: "code-comment" },
  { tag: [tags.operator, tags.bracket], class: "code-quiet" },
]);

export const qalaLanguage = [language, indent, syntaxHighlighting(colours)];
