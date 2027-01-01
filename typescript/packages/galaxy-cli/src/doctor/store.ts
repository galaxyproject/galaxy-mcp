import type { BaseUrl, CredentialStore } from "../auth/types";
import { withDeadline } from "./util";

/**
 * The store as doctor reads it: each `list()` and each `get()` goes to the real store once per run,
 * with its time limit, and every later asker gets the same answer (or the same failure) at once.
 * Three checks want the same logins, and each read of a keyring-held token is a chance for the
 * keyring's own unlock prompt to appear, or for a wedged one to cost another timeout. It writes
 * nothing: `put` and `delete` are refused.
 */
export function readOnceStore(
  store: CredentialStore,
  limits: { storeMs: number; keyringMs: number },
  signal?: AbortSignal,
): CredentialStore {
  let listing: ReturnType<CredentialStore["list"]> | undefined;
  const gets = new Map<BaseUrl, ReturnType<CredentialStore["get"]>>();
  return {
    list: () => (listing ??= withDeadline(store.list(), limits.storeMs, signal)),
    get: (baseUrl) => {
      let one = gets.get(baseUrl);
      if (!one) {
        one = withDeadline(store.get(baseUrl), limits.keyringMs, signal);
        gets.set(baseUrl, one);
      }
      return one;
    },
    skipped: () => withDeadline(store.skipped(), limits.storeMs, signal),
    put: () => Promise.reject(new Error("doctor does not write to the credential store")),
    delete: () => Promise.reject(new Error("doctor does not write to the credential store")),
    preflight: () => Promise.reject(new Error("doctor does not write to the credential store")),
  };
}
