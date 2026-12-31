#!/usr/bin/env bash
# Runs the app on Linux in a hidden KWin session with settings of its own, and sends it clicks and
# keys. The commands are gpui-kit's driver protocol, one per argument. Needs KWin, Spectacle and socat.
#   tools/drive/drive.sh start [files to open]
#   tools/drive/drive.sh send 'click label:Settings' 'key escape'
#   tools/drive/drive.sh shot /tmp/settings.png
#   tools/drive/drive.sh stop
# Installed models are shared with the real app; everything else lives in $SOLOVEYKO_DRIVE.
set -euo pipefail
root=${SOLOVEYKO_DRIVE:-${TMPDIR:-/tmp}/soloveyko-drive}
# Short, because socket paths have a length limit, and apart from the real session's sockets.
runtime=${XDG_RUNTIME_DIR:-/tmp}/soloveyko-drive
socket=$runtime/driver.sock
repo=$(cd "$(dirname "$0")/../.." && pwd)

case ${1:-} in
start)
  shift
  (cd "$repo" && cargo build -q -p soloveyko --features "${SOLOVEYKO_FEATURES:-webgpu},driver")
  "$0" stop
  mkdir -p "$root"/{home,config,cache}
  mkdir -p -m 700 "$runtime"
  # No services: the app must not reach the desktop's portals or keyring.
  cat >"$root/bus.conf" <<XML
<busconfig><type>session</type><listen>unix:dir=$runtime</listen>
<policy context="default"><allow send_destination="*" eavesdrop="true"/><allow eavesdrop="true"/><allow own="*"/></policy></busconfig>
XML
  # Sound still goes to the real server.
  export PULSE_SERVER=${PULSE_SERVER:-unix:${XDG_RUNTIME_DIR:-}/pulse/native} PIPEWIRE_RUNTIME_DIR=${XDG_RUNTIME_DIR:-}
  export SOLOVEYKO_MODELS=${SOLOVEYKO_MODELS:-${XDG_DATA_HOME:-$HOME/.local/share}/soloveyko/models}
  export HOME=$root/home XDG_CONFIG_HOME=$root/config XDG_CACHE_HOME=$root/cache SOLOVEYKO_NO_UPDATER=${SOLOVEYKO_NO_UPDATER-1}
  export SOLOVEYKO_NO_MODEL_UPDATES=${SOLOVEYKO_NO_MODEL_UPDATES-1}
  export XDG_RUNTIME_DIR=$runtime
  unset CLAUDE_CONFIG_DIR CODEX_HOME DISPLAY WAYLAND_DISPLAY DBUS_SESSION_BUS_ADDRESS
  export GPUI_KIT_DRIVER=socket:$socket GPUI_KIT_DRIVER_SIZE=${SIZE:-1400x900}
  export KWIN_SCREENSHOT_NO_PERMISSION_CHECKS=1
  command=$(printf '%q ' env WAYLAND_DISPLAY=soloveyko-drive "$repo/target/debug/soloveyko" ${1:+open} "$@")
  size=${GPUI_KIT_DRIVER_SIZE/x/ }
  setsid dbus-run-session --config-file="$root/bus.conf" bash -c 'echo "$DBUS_SESSION_BUS_ADDRESS" >"$XDG_RUNTIME_DIR/bus"; exec "$@"' _ \
    kwin_wayland --virtual --width "${size% *}" --height "$((${size#* } + 40))" --no-lockscreen \
    --no-global-shortcuts --socket "soloveyko-drive" --exit-with-session "$command" >"$root/log" 2>&1 &
  echo $! >"$root/pid"
  for _ in $(seq 100); do [ -S "$socket" ] && exit 0; sleep 0.2; done
  tail -20 "$root/log"; exit 1
  ;;
send)
  shift
  printf '%s\n' "$@" | socat -t 120 - "UNIX-CONNECT:$socket"
  ;;
shot)
  # The Linux window can't be read back through the driver, so the hidden desktop is captured instead.
  HOME=$root/home XDG_RUNTIME_DIR=$runtime WAYLAND_DISPLAY=soloveyko-drive DBUS_SESSION_BUS_ADDRESS=$(cat "$runtime/bus") \
    QT_QPA_PLATFORM=wayland spectacle --background --nonotify --fullscreen --output "$2" 2>>"$root/log"
  ;;
stop)
  if [ -f "$root/pid" ]; then
    group=$(cat "$root/pid")
    kill -- -"$group" 2>/dev/null || true
    # Its sockets have the same names as the next session's, so it must be gone first.
    for _ in $(seq 50); do kill -0 -- -"$group" 2>/dev/null || break; sleep 0.1; done
    kill -9 -- -"$group" 2>/dev/null || true
  fi
  rm -rf "$root/pid" "$runtime"
  ;;
*) sed -n '2,9p' "$0"; exit 1 ;;
esac
