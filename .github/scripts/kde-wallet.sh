# Sourced in a session bus of its own: start KDE's wallet (ksecretd) and make and open its one
# wallet, kdewallet, with the password in $1, as pam_kwallet does at login: the password's hash on
# ksecretd's pamOpen. Without it, the first write starts the new-wallet wizard instead.
# shellcheck shell=bash
# On a runner only: it deletes every wallet in ~/.local/share/kwalletd, which on a desktop are yours.
if [ -z "${GITHUB_ACTIONS:-}" ]; then
  echo "kde-wallet.sh is for CI: it deletes ~/.local/share/kwalletd" >&2
  # `return` only works sourced. Run as a script it fails, and what follows would delete the wallets.
  # shellcheck disable=SC2317
  return 1 2>/dev/null || exit 1
fi
rm -rf "$HOME/.local/share/kwalletd"
mkdir -p "$HOME/.local/share/kwalletd"
ksecretd >/tmp/ksecretd.log 2>&1 &
for _ in $(seq 1 50); do
  gdbus introspect --session --dest org.kde.ksecretd --object-path /ksecretd >/dev/null 2>&1 && break
  sleep 0.2
done
hash=$(python3 - "$1" <<'PY'
import hashlib, os, sys
d = os.path.expanduser("~/.local/share/kwalletd")
salt = os.urandom(56)
open(os.path.join(d, "kdewallet.salt"), "wb").write(salt)
key = hashlib.pbkdf2_hmac("sha512", sys.argv[1].encode(), salt, 50000, 56)
print("[" + ",".join("0x%02x" % b for b in key) + "]")
PY
)
gdbus call --session --dest org.kde.ksecretd --object-path /ksecretd \
  --method org.kde.KWallet.pamOpen kdewallet "$hash" 0 >/dev/null
gdbus call --session --dest org.kde.ksecretd --object-path /ksecretd \
  --method org.kde.KWallet.isOpen kdewallet | grep -q true
