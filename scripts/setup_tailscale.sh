#!/usr/bin/env bash
# Install Tailscale on a Raspberry Pi (tested target: Pi Zero 2 W, Raspberry Pi OS)
# and join it to your tailnet.
#
# Run from your laptop (same Wi-Fi as the Pi). Copy it over first so sudo
# gets a real terminal to prompt for the password on (piping the script via
# stdin with `bash -s` leaves sudo with no TTY):
#   scp scripts/setup_tailscale.sh tenz@tenz.local:~
#   ssh -t tenz@tenz.local 'bash ~/setup_tailscale.sh'
#
# Optional env vars:
#   TS_AUTHKEY=tskey-...   join without opening a login link (from the Tailscale admin console)
#   TS_HOSTNAME=tenz       name the Pi shows up as in your tailnet (default: tenz)
#   TS_SSH=1               enable Tailscale SSH (default: 1; set 0 to keep plain OpenSSH only)
set -euo pipefail

TS_HOSTNAME="${TS_HOSTNAME:-tenz}"
TS_SSH="${TS_SSH:-1}"

echo "==> Installing Tailscale (official installer)"
if ! command -v tailscale >/dev/null 2>&1; then
  curl -fsSL https://tailscale.com/install.sh | sh
else
  echo "    already installed: $(tailscale version | head -1)"
fi

echo "==> Enabling tailscaled at boot"
sudo systemctl enable --now tailscaled

args=(--hostname="$TS_HOSTNAME")
[ "$TS_SSH" = "1" ] && args+=(--ssh)
[ -n "${TS_AUTHKEY:-}" ] && args+=(--authkey="$TS_AUTHKEY")

echo "==> Joining tailnet (open the login link below if one is printed)"
sudo tailscale up "${args[@]}"

echo
echo "==> Done"
tailscale ip -4
tailscale status | head -5
echo
echo "From any device on your tailnet: ssh ${USER}@${TS_HOSTNAME}"
