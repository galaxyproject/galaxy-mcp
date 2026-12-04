/** How long a request may be unanswered before the person is told gxy is still waiting for it. */
export const SLOW_REQUEST_AFTER_MS = 5000;

/**
 * `inner`, telling `onSlow` once for each request that has not answered after `afterMs`. The
 * notice is a hook, so the wrapper prints nothing and each caller says it in its own words;
 * `limitMs` is the time the request really gets, passed on so the notice can say when gxy gives up.
 *
 * A plain timer, cleared as soon as the request settles (answers, fails or is aborted), so it never
 * keeps the process alive and a test can fake it. A hook that throws is ignored: a notice must not
 * break the request it is about.
 */
export function withSlowNotice(
  inner: typeof fetch,
  opts: { limitMs: number; afterMs?: number; onSlow?: (limitMs: number) => void },
): typeof fetch {
  const { onSlow, limitMs } = opts;
  if (!onSlow) return inner;
  const afterMs = opts.afterMs ?? SLOW_REQUEST_AFTER_MS;
  return async (input, init) => {
    const timer = setTimeout(() => {
      try {
        onSlow(limitMs);
      } catch {
        /* a notice that fails is not worth failing the request for */
      }
    }, afterMs);
    try {
      return await inner(input, init);
    } finally {
      clearTimeout(timer);
    }
  };
}
