import { homedir } from "node:os";
import { isAbsolute, join, posix, win32 } from "node:path";

/**
 * Where `gxy` keeps its files: `$GXY_CONFIG_DIR`, else `$XDG_CONFIG_HOME/gxy`, else
 * `~/.config/gxy`: gh's order (`GH_CONFIG_DIR`, `XDG_CONFIG_HOME`, `~/.config/gh`) with `gxy` in
 * place of `gh`. Env and home directory are parameters so tests never see the real ones.
 *
 * Empty variables count as unset, and a relative `GXY_CONFIG_DIR` or `XDG_CONFIG_HOME` is ignored
 * (the XDG spec says so for its own): a relative path would put the credential file wherever the
 * command happened to be run, possibly inside a repository. `isAbsolute` rather than a leading
 * `/`, so a Windows path counts too.
 */
export function configDir(env: Record<string, string | undefined>, home: string): string {
  const own = env.GXY_CONFIG_DIR;
  if (own && isAbsolute(own)) return own;
  const xdg = env.XDG_CONFIG_HOME;
  if (xdg && isAbsolute(xdg)) return join(xdg, "gxy");
  return join(home, ".config", "gxy");
}

/**
 * The credential file inside the config directory `dir`, joined with `platform`'s separator, so a
 * caller that judges another machine's paths (doctor, in tests) names the file as that machine would.
 */
export function hostsFile(dir: string, platform: NodeJS.Platform = process.platform): string {
  return (platform === "win32" ? win32 : posix).join(dir, "hosts.yml");
}

/**
 * `path` as it is shown to a person: `~/…` when it lies under their home directory, as it is
 * otherwise. Whole path components only, so `/home/tomx` is not under `/home/tom`; the home
 * directory itself is `~`. A home of `/` (or none) is not worth abbreviating to. Windows paths
 * compare without regard to case and keep their own separator. Platform and home are parameters so
 * tests need no other machine.
 */
export function tildePath(
  path: string,
  home: string = homedir(),
  platform: NodeJS.Platform = process.platform,
): string {
  const flavour = platform === "win32" ? win32 : posix;
  const sep = flavour.sep;
  const base = home.length > 1 ? home.replace(/[\\/]+$/, "") : home;
  if (base === "" || base === "/" || base === sep) return path;
  const fold = (p: string) => (platform === "win32" ? p.toLowerCase() : p);
  if (fold(path) === fold(base)) return "~";
  if (fold(path).startsWith(fold(base) + sep)) return `~${path.slice(base.length)}`;
  return path;
}

/**
 * What to say about who can read the plaintext `hosts.yml` in `dir`, as a phrase for "(...)".
 *
 * On POSIX the file is 0600 in a 0700 directory, so "readable only by you" is true. On Windows
 * mode bits do nothing: the file gets whatever its folder's ACL passes down. Under the user's
 * profile that is the user, SYSTEM and Administrators, so the claim holds. Anywhere else (a
 * `GXY_CONFIG_DIR` on a shared drive, `C:\tools`) the folder typically passes down
 * `BUILTIN\Users` read access, so the claim would be false and we say what is true instead.
 * Platform and home are parameters so tests need no Windows.
 */
export function fileAccessPhrase(
  dir: string,
  platform: NodeJS.Platform = process.platform,
  home: string = homedir(),
): string {
  if (platform !== "win32") return "readable only by you";
  const rel = win32.relative(home, dir);
  const inProfile = rel === "" || (!rel.startsWith("..") && !win32.isAbsolute(rel));
  return inProfile
    ? "readable only by you"
    : "with the permissions it inherits from its folder, so other users may be able to read it";
}
