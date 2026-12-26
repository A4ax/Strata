#!/bin/bash
# Optional cold-start tuning for the Qwen4 P100 deploy.
# Does not modify the engine, model files, quantization, expert profile or config.
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    echo "Run as root: sudo DATA_DIR=/path/to/qwen4-data $0" >&2
    exit 1
fi

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
DEFAULT_DATA_DIR="/home/$(logname 2>/dev/null || echo "${SUDO_USER:-$USER}")/strata-data/qwen4-35b-q4kxl"
DATA_DIR="${DATA_DIR:-$DEFAULT_DATA_DIR}"

if [ ! -f "$DATA_DIR/models/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file" ]; then
    echo "Please set DATA_DIR to the Qwen4 data directory (missing PLE table under $DATA_DIR)" >&2
    exit 1
fi
if [ ! -f "$SCRIPT_DIR/qwen4-preload.sh" ]; then
    echo "Missing $SCRIPT_DIR/qwen4-preload.sh" >&2
    exit 1
fi

# 1. Sequential page-cache preload before Docker starts.
install -m 755 "$SCRIPT_DIR/qwen4-preload.sh" /usr/local/sbin/qwen4-preload.sh

cat > /etc/systemd/system/qwen4-preload.service <<EOF
[Unit]
Description=Preload Qwen4 PLE table and small model files into page cache
After=local-fs.target
Before=docker.service qwen4-compose.service
ConditionPathExists=$DATA_DIR/models/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file

[Service]
Type=oneshot
RemainAfterExit=yes
Environment=QWEN4_DATA_DIR=$DATA_DIR
ExecStart=/usr/local/sbin/qwen4-preload.sh
TimeoutStartSec=300

[Install]
WantedBy=multi-user.target
EOF

mkdir -p /etc/systemd/system/docker.service.d
cat > /etc/systemd/system/docker.service.d/10-qwen4-preload.conf <<'EOF'
[Unit]
Wants=qwen4-preload.service
After=qwen4-preload.service
EOF

# 2. CPU performance governor for the load phase.
cat > /etc/systemd/system/cpu-performance.service <<'EOF'
[Unit]
Description=Set all CPU governors to performance for model loading
After=systemd-udevd.service local-fs.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/bin/sh -c 'for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > "$f"; done'

[Install]
WantedBy=multi-user.target
EOF

for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    echo performance > "$f" 2>/dev/null || true
done

# 3. Raise readahead/nr_requests on the root block device (model files live there).
SRC=$(findmnt -n -o SOURCE / 2>/dev/null || true)
if [ -n "$SRC" ] && [ -b "$SRC" ]; then
    DISK=$(lsblk -no PKNAME "$SRC" 2>/dev/null | head -1 || true)
    [ -n "$DISK" ] || DISK=$(basename "$SRC")
    if [ -e "/sys/block/$DISK/queue/read_ahead_kb" ]; then
        echo 2048 > "/sys/block/$DISK/queue/read_ahead_kb" || true
        if [ -e "/sys/block/$DISK/queue/nr_requests" ]; then
            echo 128 > "/sys/block/$DISK/queue/nr_requests" || true
        fi
        cat > /etc/udev/rules.d/60-qwen4-io.rules <<EOF
ACTION=="add|change", KERNEL=="$DISK", ATTR{queue/read_ahead_kb}="2048", ATTR{queue/nr_requests}="128"
EOF
        echo "Set readahead for /dev/$DISK"
    fi
fi

systemctl daemon-reload
systemctl enable qwen4-preload.service cpu-performance.service >/dev/null
systemctl start cpu-performance.service 2>/dev/null || true

cat <<EOF
Installed optional Qwen4 startup tuning for $DATA_DIR.

Changes are host-only (no engine/model/config changes):
  - /usr/local/sbin/qwen4-preload.sh
  - /etc/systemd/system/qwen4-preload.service
  - /etc/systemd/system/docker.service.d/10-qwen4-preload.conf
  - /etc/systemd/system/cpu-performance.service
  - /etc/udev/rules.d/60-qwen4-io.rules (when a block device is detected)

The preload service and Docker drop-in apply on the next boot.
To roll back:
  systemctl disable --now qwen4-preload.service cpu-performance.service
  rm -f /etc/systemd/system/qwen4-preload.service /etc/systemd/system/cpu-performance.service
  rm -rf /etc/systemd/system/docker.service.d /etc/udev/rules.d/60-qwen4-io.rules
  rm -f /usr/local/sbin/qwen4-preload.sh
  systemctl daemon-reload
EOF
