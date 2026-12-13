#!/usr/bin/env bash
# Lock down SSH: key-only login, no root login. Run as root AFTER you have confirmed you can log in
# with your key as the admin user in a second window. Undo: delete the file below and reload ssh.
set -euo pipefail
CONF=/etc/ssh/sshd_config.d/00-checkpoint-hardening.conf
ADMIN_USER=${1:-${ADMIN_USER:-}}

[ "$(id -u)" -eq 0 ] || { echo "Run this as root (or with sudo)."; exit 1; }
if [ -z "$ADMIN_USER" ] || ! id "$ADMIN_USER" >/dev/null 2>&1; then
  echo "Usage: sudo bash harden-ssh.sh <admin-user>   (the user you log in as with your key)"; exit 1
fi
AK="/home/$ADMIN_USER/.ssh/authorized_keys"
if ! grep -qE '^(ssh-(ed25519|rsa)|ecdsa-sha2-|sk-)' "$AK" 2>/dev/null; then
  echo "STOP: $AK has no SSH key. Add your key first, or you will be locked out."; exit 1
fi

cat > "$CONF" <<EOF
# Added by checkpoint-traffic server/harden-ssh.sh
PermitRootLogin no
PasswordAuthentication no
KbdInteractiveAuthentication no
PubkeyAuthentication yes
AllowUsers $ADMIN_USER
EOF
chmod 644 "$CONF"

if ! sshd -t 2>/tmp/sshd-test.err; then
  echo "SSH config test failed, undoing:"; cat /tmp/sshd-test.err; rm -f "$CONF"; exit 1
fi
if [ -d /run/systemd/system ]; then
  systemctl reload ssh 2>/dev/null || systemctl restart ssh 2>/dev/null || systemctl reload sshd 2>/dev/null || systemctl restart sshd
else
  pkill -HUP -x sshd || service ssh reload || true
fi
echo
echo "SSH locked down: only '$ADMIN_USER' with a key can log in; passwords and root login are off."
echo "Keep this window open and check that a NEW window can still log in before you close it."
echo "To undo: sudo rm $CONF && sudo systemctl reload ssh"
