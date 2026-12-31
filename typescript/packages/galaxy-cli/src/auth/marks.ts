/**
 * The marks that open a line `gxy auth` or `gxy doctor` prints, and their colour: `✓` (done) in green, `!` (look
 * at this) in yellow, `✗` (failed) in red. Only the mark is coloured, never the message after it.
 *
 * Colour follows the conventions people already set for other tools, read from the environment the
 * command was given (never `process.env`):
 *
 * - `NO_COLOR` set to anything but empty turns it off, and beats everything below (no-color.org);
 * - `CLICOLOR_FORCE` set to anything but empty or `0` turns it on even when stderr is not a
 *   terminal, so a pager that understands colour can show it;
 * - `CLICOLOR=0` turns it off;
 * - otherwise it is on when stderr is a terminal and `TERM` is not `dumb`.
 *
 * A log or a pipe therefore gets plain text unless somebody asked for more.
 */

type Env = Record<string, string | undefined>;

export function colourEnabled(stream: { isTTY?: boolean }, env: Env): boolean {
  if (env.NO_COLOR) return false;
  if (env.CLICOLOR_FORCE && env.CLICOLOR_FORCE !== "0") return true;
  if (env.CLICOLOR === "0") return false;
  return stream.isTTY === true && env.TERM !== "dumb";
}

const COLOURS: Record<string, number> = { "✓": 32, "!": 33, "✗": 31 };

/**
 * `text` with the mark that opens each of its lines coloured, when `colour` is true. A mark is `✓`,
 * `!` or `✗` followed by a space, after any indentation; anything else is left as it is, so a `!`
 * in the middle of a sentence is not touched.
 */
export function paintMarks(text: string, colour: boolean): string {
  if (!colour) return text;
  return text.replace(/^(\s*)([✓!✗])(?= )/gm, (_all, indent: string, mark: string) => {
    return `${indent}\x1b[${COLOURS[mark]}m${mark}\x1b[39m`;
  });
}
