/**
 * Long lines, broken between words to fit the terminal, with the rest of the line indented. Left to
 * itself a terminal breaks a line anywhere and starts the rest at the left edge, among the marks.
 *
 * A command is never broken, even when it is longer than the terminal: pasted back, each line would
 * run as a command of its own. Nor is any other word, such as a web address. The terminal still
 * wraps one of those, and copies it whole.
 */
import { stripVTControlCharacters } from "node:util";

/** The commands our messages tell a person to run, each with a `# comment` that follows it. */
const COMMANDS = [
  /(?:printf %s "\$KEY" \| )?\b(?:gxy|galaxy-cli) (?:auth [a-z]+|api \S+|doctor)(?: --[a-z-]+(?: (?!-)\S+)?)*/g,
  // The path is quoted as the shell needs it (`shellPath`): ~/'My Config/hosts.yml'
  /\bchmod \d+ (?:'[^']*'|\\.|[^\s'\\])+(?: +#.*)?/g,
  /\b(?:export|unset) [A-Z_]\S*/g,
];
/** Stands in for a space inside a command. `sanitize` leaves no control character in a message. */
const HELD_SPACE = "\x1f";
/** Narrower than this, wrapping would leave little but indentation. */
const MIN_COLUMNS = 20;

/** What a line opens with: its indentation and its mark, if it has one. */
const OPENING = /^ *(?:[✓!✗-] )?/;
/** Characters a terminal may draw two columns wide. Too many here only breaks a line early. */
const WIDE = /[\u2e80-\uffff\u{10000}-\u{10ffff}]/gu;
const widthOf = (s: string): number => stripVTControlCharacters(s).replace(WIDE, "xx").length;

/**
 * `text` with each line that is too long for `stream` wrapped, when `stream` is a terminal that says
 * how wide it is; anything else gets `text` as it is. What follows a break goes under the text after
 * the mark, or two columns further in than a line that has none.
 */
export function wrapLines(text: string, stream: { isTTY?: boolean; columns?: number }): string {
  const columns = stream.isTTY === true ? (stream.columns ?? 0) : 0;
  if (columns < MIN_COLUMNS) return text;
  return text
    .split("\n")
    .map((line) => (widthOf(line) <= columns ? line : wrapLine(line, columns)))
    .join("\n");
}

function wrapLine(line: string, columns: number): string {
  const opening = OPENING.exec(line)?.[0] ?? "";
  // Two further in than a line with no mark, or the rest would look like the next entry of a list.
  const indent = " ".repeat(opening.length + (opening.trim() === "" ? 2 : 0));
  const held = COMMANDS.reduce(
    (s, command) => s.replace(command, (c) => c.replaceAll(" ", HELD_SPACE)),
    line,
  );
  let out = "";
  let column = 0;
  let gap = "";
  for (const part of held.split(/( +)/)) {
    if (part === "" || part.startsWith(" ")) {
      gap += part;
      continue;
    }
    const width = widthOf(part.replaceAll(HELD_SPACE, " "));
    // Not straight after the mark: the next line would start no further left.
    if (column + gap.length > indent.length && column + gap.length + width > columns) {
      out += `\n${indent}${part}`;
      column = indent.length + width;
    } else {
      out += gap + part;
      column += gap.length + width;
    }
    gap = "";
  }
  return out.replaceAll(HELD_SPACE, " ");
}
