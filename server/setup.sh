#!/usr/bin/env bash
# One-time setup of the checkpoint-traffic live logger on a small Ubuntu 24.04 server.
#
#   curl -fsSL https://raw.githubusercontent.com/RonsonTKM/checkpoint-traffic/main/server/setup.sh -o setup.sh
#   sudo bash setup.sh
#
# What it does (asks before each step that needs you):
#   1. installs git + Python and the logger's packages
#   2. creates your admin login (key only) and a locked-down 'ctlog' user that runs the logger
#   3. makes a GitHub deploy key so the server can push data to the repo (you add it on GitHub)
#   4. stores your LTA key in /etc/checkpoint-logger.env (readable by the logger only, never printed)
#   5. starts the logger as a service (restarts itself, starts on boot, keeps no images)
#   6. optionally locks SSH down to key-only login, after you've tested your key works
# Safe to run again: it skips what's already done.
set -euo pipefail

REPO_SSH=${REPO_SSH:-git@github.com:RonsonTKM/checkpoint-traffic.git}
REPO_WEB=https://github.com/RonsonTKM/checkpoint-traffic
APP_DIR=${APP_DIR:-/opt/checkpoint-traffic}
VENV=${VENV:-/opt/checkpoint-venv}
SVC_USER=ctlog
SVC_HOME=/var/lib/ctlog
ENV_FILE=/etc/checkpoint-logger.env
GITHUB_ED25519="github.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl"

bold() { printf '\n\033[1m%s\033[0m\n' "$*"; }
ask()  { local a; read -r -p "$1 " a </dev/tty; printf '%s' "$a"; }
pause(){ read -r -p "$1 (press Enter when done) " _ </dev/tty; }

[ "$(id -u)" -eq 0 ] || { echo "Please run with sudo (or as root)."; exit 1; }
[ -r /dev/tty ] || { echo "Run this from a terminal: download it first, then 'sudo bash setup.sh'."; exit 1; }
HAS_SYSTEMD=0; [ -d /run/systemd/system ] && HAS_SYSTEMD=1

# ---------------------------------------------------------------- 1. packages
bold "Step 1/6: installing packages (takes a few minutes)"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git python3-venv python3-pip curl ca-certificates openssh-client cron unattended-upgrades >/dev/null
free_gb=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
echo "Free disk: ${free_gb} GB"

# ---------------------------------------------------------------- 2. users
bold "Step 2/6: your admin login"
ADMIN_USER=${ADMIN_USER:-$(ask "Pick a username for yourself on this server [ronson]:")}
ADMIN_USER=${ADMIN_USER:-ronson}
if ! id "$ADMIN_USER" >/dev/null 2>&1; then
  adduser --disabled-password --gecos "" "$ADMIN_USER" >/dev/null
fi
usermod -aG sudo "$ADMIN_USER"
echo "$ADMIN_USER ALL=(ALL) NOPASSWD:ALL" > "/etc/sudoers.d/90-$ADMIN_USER" && chmod 440 "/etc/sudoers.d/90-$ADMIN_USER"
AK="/home/$ADMIN_USER/.ssh/authorized_keys"
install -d -m 700 -o "$ADMIN_USER" -g "$ADMIN_USER" "/home/$ADMIN_USER/.ssh"
touch "$AK"; chmod 600 "$AK"; chown "$ADMIN_USER:$ADMIN_USER" "$AK"
if grep -qE '^(ssh-(ed25519|rsa)|ecdsa-sha2-|sk-)' "$AK"; then
  echo "Your SSH key is already set up for $ADMIN_USER."
else
  echo "Paste your PUBLIC key (one line starting with ssh-ed25519 ...). On Windows, get it with:"
  echo "    type \$env:USERPROFILE\\.ssh\\id_ed25519.pub"
  while true; do
    key=$(ask "Public key:")
    if printf '%s' "$key" | grep -qE '^(ssh-(ed25519|rsa)|ecdsa-sha2-[a-z0-9-]+|sk-[a-z0-9@.-]+) [A-Za-z0-9+/=]+'; then
      printf '%s\n' "$key" >> "$AK"; break
    fi
    echo "That doesn't look like a public key (it should start with ssh-ed25519). Try again."
  done
fi

if ! id "$SVC_USER" >/dev/null 2>&1; then
  useradd --system --home-dir "$SVC_HOME" --create-home --shell /usr/sbin/nologin "$SVC_USER"
fi

# ---------------------------------------------------------------- 3. deploy key
bold "Step 3/6: GitHub deploy key (lets this server push data to the repo, nothing else)"
SSHD="$SVC_HOME/.ssh"
install -d -m 700 -o "$SVC_USER" -g "$SVC_USER" "$SSHD"
if [ ! -f "$SSHD/id_ed25519" ]; then
  sudo -u "$SVC_USER" ssh-keygen -q -t ed25519 -N "" -C "checkpoint-server@$(hostname)" -f "$SSHD/id_ed25519"
fi
# GitHub's host keys, fetched over HTTPS (falls back to the published ed25519 key)
if keys=$(curl -fsS https://api.github.com/meta | python3 -c 'import json,sys; [print(k) for k in json.load(sys.stdin)["ssh_keys"]]' 2>/dev/null) && [ -n "$keys" ]; then
  { while read -r k; do echo "github.com $k"; echo "[ssh.github.com]:443 $k"; done <<<"$keys"; } > "$SSHD/known_hosts"
else
  { echo "$GITHUB_ED25519"; echo "[ssh.github.com]:443 ${GITHUB_ED25519#github.com }"; } > "$SSHD/known_hosts"
fi
chown "$SVC_USER:$SVC_USER" "$SSHD/known_hosts"
as_svc() { sudo -u "$SVC_USER" -H "$@"; }
gh_ok() { as_svc git ls-remote "$REPO_SSH" HEAD >/dev/null 2>&1; }
gh_write_ok() { (cd "$APP_DIR" && as_svc git push --dry-run -q origin HEAD:refs/heads/server-write-test >/dev/null 2>&1); }  # dry run: creates nothing
if ! gh_ok; then
  echo
  echo "Add this key on GitHub:"
  echo "  1. Open $REPO_WEB/settings/keys/new"
  echo "  2. Title: kim-server-1"
  echo "  3. Key: copy the whole line below"
  echo "  4. Tick 'Allow write access', then 'Add key'"
  echo
  cat "$SSHD/id_ed25519.pub"
  echo
  pause "Added it?"
fi
if ! gh_ok; then
  # some networks block port 22: use GitHub's SSH-over-443 endpoint
  printf 'Host github.com\n  HostName ssh.github.com\n  Port 443\n' > "$SSHD/config"
  chown "$SVC_USER:$SVC_USER" "$SSHD/config"
fi
for _ in 1 2 3; do gh_ok && break; pause "GitHub doesn't accept the key yet. Check step 3 above, then try again."; done
gh_ok || { echo "Still can't reach GitHub with the deploy key. Stopping here; run the script again later."; exit 1; }
echo "GitHub access OK."

# ---------------------------------------------------------------- code + Python
if [ ! -d "$APP_DIR/.git" ]; then
  install -d -o "$SVC_USER" -g "$SVC_USER" "$APP_DIR"
  as_svc git clone -q "$REPO_SSH" "$APP_DIR"
else
  (cd "$APP_DIR" && as_svc git pull -q --rebase) || true
fi
gh_write_ok || { echo "The deploy key can read but not push: on GitHub, edit the key and tick 'Allow write access', then run this again."; exit 1; }
echo "Push access OK."
if [ ! -x "$VENV/bin/python" ]; then python3 -m venv "$VENV"; fi
grep -v -i '^scikit-learn' "$APP_DIR/requirements.txt" > /tmp/ct-req.txt   # scikit-learn is only for offline analysis
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -r /tmp/ct-req.txt
chown -R "$SVC_USER:$SVC_USER" "$APP_DIR" "$VENV"   # the logger reinstalls packages itself when requirements.txt changes

# ---------------------------------------------------------------- 4. LTA key
bold "Step 4/6: LTA DataMall key (optional; adds bus, speed and incident data)"
touch "$ENV_FILE"; chown root:"$SVC_USER" "$ENV_FILE"; chmod 640 "$ENV_FILE"
if grep -q '^LTA_ACCOUNT_KEY=.\+' "$ENV_FILE"; then
  ans=$(ask "An LTA key is already saved. Replace it? [y/N]:")
else ans=y; fi
if [[ "$ans" =~ ^[Yy] ]]; then
  read -r -s -p "Paste your LTA AccountKey (typing is hidden; press Enter to skip): " lta </dev/tty; echo
  sed -i '/^LTA_ACCOUNT_KEY=/d' "$ENV_FILE"
  [ -n "$lta" ] && printf 'LTA_ACCOUNT_KEY=%s\n' "$lta" >> "$ENV_FILE"
  unset lta
  if grep -q '^LTA_ACCOUNT_KEY=.\+' "$ENV_FILE"; then
    code=$(set -a; . "$ENV_FILE"; curl -s -o /dev/null -w '%{http_code}' -H "AccountKey: $LTA_ACCOUNT_KEY" \
           "https://datamall2.mytransport.sg/ltaodataservice/TrafficIncidents" || true)
    case "$code" in
      200) echo "LTA key works.";;
      401|403) echo "LTA said the key is not valid ($code). The logger still runs without it; re-run this script to replace it.";;
      *) echo "Couldn't check the LTA key right now (HTTP $code). It's saved; the logger will try it.";;
    esac
  fi
fi
grep -q '^POLL_SECONDS=' "$ENV_FILE" || echo "POLL_SECONDS=120" >> "$ENV_FILE"
grep -q '^TZ=' "$ENV_FILE" || echo "TZ=Asia/Singapore" >> "$ENV_FILE"
# Detector threads: small VPS/containers often report far more CPUs than they get (proot: 64 shown, 1.25 real)
grep -q '^ORT_THREADS=' "$ENV_FILE" || echo "ORT_THREADS=2" >> "$ENV_FILE"

# ---------------------------------------------------------------- 5. service
bold "Step 5/6: starting the logger"
timedatectl set-timezone Asia/Singapore 2>/dev/null || true
if [ "$HAS_SYSTEMD" = 1 ]; then
  cat > /etc/systemd/system/checkpoint-logger.service <<EOF
[Unit]
Description=Checkpoint traffic live logger (polls LTA cameras, pushes counts to GitHub)
After=network-online.target
Wants=network-online.target

[Service]
User=$SVC_USER
EnvironmentFile=$ENV_FILE
Environment=VENV=$VENV HOME=$SVC_HOME YOLOX_CACHE=$SVC_HOME/.cache/yolox
ExecStart=/bin/bash $APP_DIR/server/run-logger.sh
Restart=always
RestartSec=30
Nice=5
MemoryMax=2G
NoNewPrivileges=yes
ProtectSystem=full
PrivateTmp=yes

[Install]
WantedBy=multi-user.target
EOF
  mkdir -p /etc/systemd/journald.conf.d
  printf '[Journal]\nSystemMaxUse=200M\n' > /etc/systemd/journald.conf.d/checkpoint.conf
  systemctl restart systemd-journald || true
  systemctl daemon-reload
  systemctl enable --now checkpoint-logger.service >/dev/null
  systemctl restart checkpoint-logger.service
  STATUS_CMD="sudo systemctl status checkpoint-logger"
  LOGS_CMD="sudo journalctl -u checkpoint-logger -f"
else
  # no systemd (some container hosts): keep it alive with cron instead.
  # A lock, not pgrep: under proot pgrep -u never matches, which started a new logger every minute.
  # flock holds the lock for as long as the logger runs; a second start fails the lock and exits at once.
  cat > /usr/local/bin/checkpoint-logger-keepalive <<EOF
#!/bin/bash
LOCK=/var/lock/checkpoint-logger.lock
flock -n \$LOCK true || exit 0
cd $APP_DIR && set -a && . $ENV_FILE && set +a && \
  VENV=$VENV HOME=$SVC_HOME YOLOX_CACHE=$SVC_HOME/.cache/yolox \
  nohup flock -n \$LOCK sudo -E -u $SVC_USER /bin/bash $APP_DIR/server/run-logger.sh >> /var/log/checkpoint-logger.log 2>&1 &
EOF
  chmod 755 /usr/local/bin/checkpoint-logger-keepalive
  echo "* * * * * root /usr/local/bin/checkpoint-logger-keepalive" > /etc/cron.d/checkpoint-logger
  printf '/var/log/checkpoint-logger.log {\n  weekly\n  rotate 4\n  compress\n  missingok\n  copytruncate\n}\n' > /etc/logrotate.d/checkpoint-logger
  service cron start >/dev/null 2>&1 || cron || true
  /usr/local/bin/checkpoint-logger-keepalive
  STATUS_CMD="ps aux | grep [r]un-logger.sh"
  LOGS_CMD="sudo tail -f /var/log/checkpoint-logger.log"
fi
echo "Logger started. The first data push takes about 6-8 minutes (it downloads the detector once)."
echo "  Check it:  $STATUS_CMD"
echo "  Watch it:  $LOGS_CMD"

# ---------------------------------------------------------------- 6. SSH lock-down
bold "Step 6/6: lock SSH down to key-only login (recommended)"
echo "Before this step, open a NEW terminal window on your laptop and log in with your key:"
echo "    ssh -p <your port> $ADMIN_USER@<your server address>"
echo "It should log you in WITHOUT asking for the server password."
echo "Leave THIS window open while you test."
ans=$(ask "Did the key login work? Type YES to turn off password and root login, anything else to skip:")
if [ "$ans" = "YES" ]; then
  bash "$APP_DIR/server/harden-ssh.sh" "$ADMIN_USER"
else
  echo "Skipped. When ready:  sudo bash $APP_DIR/server/harden-ssh.sh $ADMIN_USER"
fi

bold "All done."
echo "Logger status:  $STATUS_CMD"
echo "Dashboard:      https://ronsontkm.github.io/checkpoint-traffic/"
