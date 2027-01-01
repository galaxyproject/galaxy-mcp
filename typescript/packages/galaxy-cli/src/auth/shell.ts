/** What no shell splits, expands or runs, so an ordinary URL or path is shown as it is. */
const PLAIN = /^[\w@%+=:,./-]+$/;

/**
 * `word` as it can be pasted into a POSIX shell as one argument: as it is when it is plain, and
 * single-quoted otherwise. For the commands our messages suggest. A Galaxy's URL can come from a
 * `.env` in somebody else's repository, and `URL` leaves `$`, `(`, `;` and `&` alone in a path, so
 * shown bare it could carry a command of its own.
 */
export function shellWord(word: string): string {
  return PLAIN.test(word) ? word : `'${word.replace(/'/g, "'\\''")}'`;
}

/** The command a message suggests for logging in to a Galaxy. */
export function loginHint(commandName: string, baseUrl: string): string {
  return `${commandName} auth login --host ${shellWord(baseUrl)}`;
}
