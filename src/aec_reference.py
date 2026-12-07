"""Feed the speaker's own playback to the XVF3800 so its echo canceller can remove it from the mic.

The XVF3800's AEC uses whatever the host plays to it over USB as the far-end reference. Our audio
goes out through another device (the HiFiBerry amp), so the array never sees it and hears music,
radio and TTS as if someone in the room were talking. This builds a PulseAudio combine sink (works
on pipewire-pulse too) that plays to both the real output and the XVF3800 at once, keeping the two
clocks in step, and makes it the default sink so mpv and a "pulse"/"default" sounddevice output
follow it. The array's own 3.5mm jack also gets the audio; leave it unplugged.

Volume is applied after the split, on the real output only: the combined sink and the array stay at
100%, so the echo canceller always gets the full signal. A reference turned down with the volume
can sit under the canceller's silence threshold, and it then never adapts. The volume tools and the
web slider set the sink volume_sink() names.
"""

import re
import shutil
import subprocess
import sys
import threading
import time

SINK_NAME = "oi_aec"
MODULE = "module-combine-sink"
# how the array's playback sink is named: pulse uses the usb product string, pipewire the vendor
XVF_MATCH = ("xvf3800", "respeaker", "seeed", "2886")

_output: str | None = None  # the sink people hear while the combined sink is up, for the volume


def volume_sink() -> str:
    """The sink whose volume is the speaker's volume: the real output while the combined sink is up
    (so the array's reference stays at full), else whatever is the default."""
    return _output or "@DEFAULT_SINK@"


def _pactl(*args: str) -> str:
    return subprocess.run(["pactl", *args], check=True, capture_output=True, text=True, timeout=10).stdout.strip()


def _sinks() -> list[str]:
    # "id\tname\tdriver\tformat\tstate"
    return [line.split("\t")[1] for line in _pactl("list", "short", "sinks").splitlines() if "\t" in line]


def _volume(sink: str) -> int:
    # "Volume: front-left: 29491 /  45% / -20.81 dB, ..." — channels move together, first will do
    match = re.search(r"(\d+)%", _pactl("get-sink-volume", sink))
    return int(match.group(1)) if match else 100


def _muted(sink: str) -> bool:
    return _pactl("get-sink-mute", sink).endswith("yes")


def _our_streams() -> list[str]:
    """Ids of the streams our sink feeds the outputs with. Both are named "<sink> output", and the
    stream-restore module puts a volume saved under that name back on them, so a level or mute
    left over from earlier can silence the array's copy while the room still hears the music."""
    ids, current = [], None
    for line in _pactl("list", "sink-inputs").splitlines():
        line = line.strip()
        if line.startswith("Sink Input #"):
            current = line[len("Sink Input #"):]
        elif current and line == f'media.name = "{SINK_NAME} output"':
            ids.append(current)
    return ids


def _full_reference(output: str, xvf: str, level: float = 1.0):
    """Our sink at 100% and the array at `level` (0-1 linear, 1 = the full signal), unmuted. Any level or mute already on our sink (set before
    volume moved to the output, or by hand) is moved onto the output, so loudness doesn't jump."""
    level, muted = _volume(SINK_NAME), _muted(SINK_NAME)
    if level != 100:
        _pactl("set-sink-volume", output, f"{round(_volume(output) * level / 100)}%")
    if muted:
        _pactl("set-sink-mute", output, "1")
    _pactl("set-sink-volume", SINK_NAME, "100%")
    _pactl("set-sink-mute", SINK_NAME, "0")
    # a decimal is a linear factor to pactl. a weaker reference makes the array's echo suppressor
    # less aggressive: less gating of the voice, more of the music let through
    _pactl("set-sink-volume", xvf, f"{level:.3f}")
    _pactl("set-sink-mute", xvf, "0")
    for stream in _our_streams():
        _pactl("set-sink-input-volume", stream, "100%")
        _pactl("set-sink-input-mute", stream, "0")


def _is_xvf(sink: str) -> bool:
    return any(m in sink.lower() for m in XVF_MATCH)


def _our_modules() -> list[tuple[str, str]]:
    """(id, args) of every combine sink we loaded, from this run or an earlier one."""
    found = []
    for line in _pactl("list", "short", "modules").splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and parts[1] == MODULE and f"sink_name={SINK_NAME}" in parts[2]:
            found.append((parts[0], parts[2]))
    return found


def _slaves(args: str) -> list[str]:
    for arg in args.split():
        if arg.startswith("slaves="):
            return arg[len("slaves="):].split(",")
    return []


def _pick_output(sinks: list[str], output_sink: str, previous: list[str]) -> str | None:
    """The sink people actually hear: the configured one, else the default (or what was default
    before we took over), else the first that is neither ours nor the array."""
    candidates = [s for s in sinks if s != SINK_NAME and not _is_xvf(s)]
    if output_sink:
        return next((s for s in candidates if output_sink.lower() in s.lower()), None)
    default = _pactl("get-default-sink")
    if default in candidates:
        return default
    for s in previous:
        if s in candidates:
            return s
    return candidates[0] if candidates else None


def _remove(log):
    global _output
    _output = None
    modules = _our_modules()
    if not modules:
        return
    restore = next((s for _, args in modules for s in _slaves(args) if not _is_xvf(s)), None)
    if _pactl("get-default-sink") == SINK_NAME and restore:
        _pactl("set-default-sink", restore)
    for module_id, _ in modules:
        _pactl("unload-module", module_id)
    log(f"aec reference: off, default sink back to {restore}")


def apply(enabled: bool, output_sink: str = "", log=print, level: float = 1.0):
    """Set up (or tear down) the combine sink. Safe to call repeatedly: an existing sink with the
    same outputs is left alone, so a settings save doesn't interrupt what is playing."""
    global _output
    if sys.platform != "linux" or not shutil.which("pactl"):
        if enabled:
            log("aec reference: needs linux with pulseaudio or pipewire-pulse (pactl), skipping")
        return
    try:
        if not enabled:
            _remove(log)
            return

        sinks = _sinks()
        xvf = next((s for s in sinks if _is_xvf(s)), None)
        if xvf is None:
            log("aec reference: no XVF3800 playback sink found, is the array plugged in? skipping")
            return
        modules = _our_modules()
        output = _pick_output(sinks, output_sink, [s for _, args in modules for s in _slaves(args)])
        if output is None:
            log(f"aec reference: no output sink found{f' matching {output_sink!r}' if output_sink else ''}, skipping")
            return

        wanted = [output, xvf]
        if len(modules) == 1 and _slaves(modules[0][1]) == wanted:
            _output = output
            _full_reference(output, xvf, level)  # also moves a level left on our sink by an older version
            if _pactl("get-default-sink") != SINK_NAME:
                _pactl("set-default-sink", SINK_NAME)
            return
        for module_id, _ in modules:
            _pactl("unload-module", module_id)
        _pactl("load-module", MODULE, f"sink_name={SINK_NAME}", f"slaves={','.join(wanted)}")
        _output = output
        _full_reference(output, xvf, level)
        _pactl("set-default-sink", SINK_NAME)
        log(f"aec reference: on, playing to {output} and {xvf} (default sink {SINK_NAME}); "
            f"reference level {level:.2f}, volume {_volume(output)}% on {output}")
    except (subprocess.SubprocessError, OSError) as e:
        detail = getattr(e, "stderr", "") or e
        log(f"aec reference: pactl failed: {str(detail).strip()}")


# --- PipeWire echo cancellation ------------------------------------------------------------------
# The other way to cancel the speaker's own audio: PipeWire's echo-cancel module running the WebRTC
# canceller on the Pi. Playback goes into its sink, which passes it on to the real output and keeps it
# as the reference; the mic comes out of its source with that reference taken out. Unlike the XVF's
# canceller it measures the delay between the two devices itself and follows their clocks drifting
# apart, which is what the XVF's never managed with the HiFiBerry on a different clock.

EC_MODULE = "module-echo-cancel"
EC_SINK = "oi_ec_sink"
EC_SOURCE = "oi_ec_source"
# the canceller only: the XVF already does noise suppression and gain, and a second pass of either
# changes how the wake word model hears things
EC_AEC_ARGS = "webrtc.gain_control=false webrtc.noise_suppression=false webrtc.extended_filter=true"


def _sources() -> list[str]:
    return [line.split("\t")[1] for line in _pactl("list", "short", "sources").splitlines()
            if "\t" in line and not line.split("\t")[1].endswith(".monitor")]


def _ec_modules() -> list[tuple[str, str]]:
    found = []
    for line in _pactl("list", "short", "modules").splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and parts[1] == EC_MODULE and f"sink_name={EC_SINK}" in parts[2]:
            found.append((parts[0], parts[2]))
    return found


def _arg(args: str, key: str) -> str | None:
    for arg in args.split():
        if arg.startswith(f"{key}="):
            return arg[len(key) + 1:]
    return None


def _remove_pipewire(log):
    global _output
    modules = _ec_modules()
    if not modules:
        return
    _output = None
    restore_sink = next((_arg(args, "sink_master") for _, args in modules if _arg(args, "sink_master")), None)
    restore_source = next((_arg(args, "source_master") for _, args in modules if _arg(args, "source_master")), None)
    if restore_sink and _pactl("get-default-sink") == EC_SINK:
        _pactl("set-default-sink", restore_sink)
    if restore_source and _pactl("get-default-source") == EC_SOURCE:
        _pactl("set-default-source", restore_source)
    for module_id, _ in modules:
        _pactl("unload-module", module_id)
    _forget_park(log)
    log(f"pipewire echo cancel: off, default sink back to {restore_sink}")


def _apply_pipewire(enabled: bool, output_sink: str, log):
    global _output
    if not enabled:
        _remove_pipewire(log)
        return
    sinks, sources = _sinks(), _sources()
    mic = next((s for s in sources if _is_xvf(s)), None)
    if mic is None:
        log("pipewire echo cancel: no XVF3800 mic source found, is the array plugged in? skipping")
        return
    modules = _ec_modules()
    # the default is our own sink once we are up, so what we were playing to is the next best guess
    previous = [m for _, args in modules if (m := _arg(args, "sink_master"))]
    output = _pick_output([s for s in sinks if s != EC_SINK], output_sink, previous)
    if output is None:
        log(f"pipewire echo cancel: no output sink found{f' matching {output_sink!r}' if output_sink else ''}, skipping")
        return

    if len(modules) == 1 and _arg(modules[0][1], "sink_master") == output and _arg(modules[0][1], "source_master") == mic:
        _output = output
    else:
        for module_id, _ in modules:
            _pactl("unload-module", module_id)
        _forget_park(log)
        base = [f"sink_name={EC_SINK}", f"source_name={EC_SOURCE}", f"sink_master={output}",
                f"source_master={mic}", "aec_method=webrtc", "rate=48000", "channels=2"]
        try:
            _pactl("load-module", EC_MODULE, *base, f'aec_args="{EC_AEC_ARGS}"')
        except subprocess.CalledProcessError:
            # an older canceller that doesn't know one of the options: its defaults beat no canceller
            log("pipewire echo cancel: webrtc options refused, loading with defaults")
            _pactl("load-module", EC_MODULE, *base)
        _output = output
        log(f"pipewire echo cancel: on, playing to {output}, cancelling on {mic}")
    # the reference is what goes into our sink, so that stays at 100% and the volume is set on the
    # output after it, as with the xvf mode
    level, muted = _volume(EC_SINK), _muted(EC_SINK)
    if level != 100:
        _pactl("set-sink-volume", output, f"{round(_volume(output) * level / 100)}%")
        _pactl("set-sink-volume", EC_SINK, "100%")
    if muted:
        _pactl("set-sink-mute", output, "1")
        _pactl("set-sink-mute", EC_SINK, "0")
    if _pactl("get-default-sink") != EC_SINK:
        _pactl("set-default-sink", EC_SINK)
    if _pactl("get-default-source") != EC_SOURCE:
        _pactl("set-default-source", EC_SOURCE)


# --- parking the canceller's output while nothing plays -------------------------------------------
#
# PipeWire's canceller is one graph that runs whenever its mic side is read, and the wake word reads
# the mic all the time. Its playback stream into the real output (the HiFiBerry) runs with it, so
# that output is always open, playing silence: the amp never sleeps and the Pi runs warmer. While
# nothing plays into the canceller, its playback stream is moved onto a null sink, which leaves the
# real output with no streams so PipeWire can suspend it and ALSA closes the device. The canceller
# and the mic are untouched. Anything about to play calls output_needed() first to move it back.

PARK_SINK = "oi_parked"
PARK_AFTER = 30.0  # seconds of nothing playing before the output is let go
WATCH_EVERY = 2.0

_park_lock = threading.Lock()
_parked = False
_idle_since: float | None = None
_watcher: threading.Thread | None = None


def _sink_ids() -> dict[str, str]:
    """sink name -> pulse index"""
    out = {}
    for line in _pactl("list", "short", "sinks").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            out[parts[1]] = parts[0]
    return out


def sink_inputs() -> list[dict]:
    """Every stream playing into a sink: {id, sink, corked, owner_module, props}."""
    streams, current = [], None
    in_props = False
    for raw in _pactl("list", "sink-inputs").splitlines():
        line = raw.strip()
        if line.startswith("Sink Input #"):
            current = {"id": line[len("Sink Input #"):], "sink": None, "corked": False, "owner_module": None, "props": {}}
            streams.append(current)
            in_props = False
        elif current is None:
            continue
        elif line.startswith("Sink:"):
            current["sink"] = line.split(":", 1)[1].strip()
        elif line.startswith("Corked:"):
            current["corked"] = line.split(":", 1)[1].strip() == "yes"
        elif line.startswith("Owner Module:"):
            current["owner_module"] = line.split(":", 1)[1].strip()
        elif line == "Properties:":
            in_props = True
        elif in_props and " = " in line:
            key, value = line.split(" = ", 1)
            current["props"][key] = value.strip('"')
        elif in_props and line.endswith(":"):
            in_props = False
    return streams


def _canceller_stream(streams: list[dict], sink_ids: dict[str, str]) -> dict | None:
    """The canceller's own playback stream: the one its module owns, or failing that (pipewire-pulse
    does not always fill Owner Module in) one named for it, on the real output or the park sink."""
    modules = {module_id for module_id, _ in _ec_modules()}
    on = {sink_ids.get(_output), sink_ids.get(PARK_SINK)} - {None}
    for s in streams:
        if s["sink"] in on and s["owner_module"] in modules:
            return s
    for s in streams:
        names = " ".join(s["props"].get(k, "") for k in ("node.name", "media.name", "application.name")).lower()
        if s["sink"] in on and (EC_SINK in names or "echo" in names):
            return s
    return None


def _playing_into_canceller(streams: list[dict], sink_ids: dict[str, str]) -> bool:
    ec = sink_ids.get(EC_SINK)
    return any(s["sink"] == ec and not s["corked"] for s in streams)


def _park_sink_up():
    if PARK_SINK not in _sink_ids():
        _pactl("load-module", "module-null-sink", f"sink_name={PARK_SINK}",
               "sink_properties=device.description=oi-speaker-parked")


def _forget_park(log):
    """The canceller is being rebuilt or removed: its new stream starts on the real output."""
    global _parked, _idle_since
    with _park_lock:
        _parked = False
        _idle_since = None
    try:
        for line in _pactl("list", "short", "modules").splitlines():
            parts = line.split("\t")
            if len(parts) >= 3 and parts[1] == "module-null-sink" and f"sink_name={PARK_SINK}" in parts[2]:
                _pactl("unload-module", parts[0])
    except (subprocess.SubprocessError, OSError) as e:
        log(f"echo cancel: could not remove the park sink: {e}")


def park_output(log=print, reason: str = "idle") -> bool:
    """Move the canceller's playback off the real output so it can close. True when it moved."""
    global _parked
    with _park_lock:
        if _parked or _output is None or not _ec_modules():
            return False
        try:
            _park_sink_up()
            ids = _sink_ids()
            stream = _canceller_stream(sink_inputs(), ids)
            if stream is None:
                log("echo cancel: can't find the canceller's playback stream, leaving the output open")
                return False
            _pactl("move-sink-input", stream["id"], PARK_SINK)
            _parked = True
            log(f"echo cancel: output parked ({reason}), {_output} can sleep")
            return True
        except (subprocess.SubprocessError, OSError) as e:
            log(f"echo cancel: parking failed: {e}")
            return False


def output_needed(log=print):
    """Call before playing anything: brings the real output back if it was parked. Cheap when it
    was not, so every sound can call it."""
    global _parked, _idle_since
    _idle_since = None
    if not _parked:
        return
    with _park_lock:
        if not _parked:
            return
        try:
            stream = _canceller_stream(sink_inputs(), _sink_ids())
            if stream is not None and _output:
                _pactl("move-sink-input", stream["id"], _output)
            _parked = False
            log(f"echo cancel: output back on {_output}")
        except (subprocess.SubprocessError, OSError) as e:
            log(f"echo cancel: unparking failed: {e}")


def park_status() -> dict:
    try:
        canceller = bool(_ec_modules())
    except (subprocess.SubprocessError, OSError):
        canceller = False
    return {"canceller": canceller, "parked": _parked, "idle_for": None if _idle_since is None else round(time.monotonic() - _idle_since),
            "park_after": PARK_AFTER, "output": _output}


def start_watcher(is_asleep, keep_open, log=print):
    """Watch for the canceller going quiet and park its output after PARK_AFTER seconds (at once
    while asleep). `keep_open()` true holds it open through quiet stretches that are about to end in
    a sound — a conversation turn, the rest between interval timer beeps. Also the backstop for a sound that forgot output_needed(): anything playing into
    the canceller while parked brings the output back within WATCH_EVERY."""
    global _watcher
    if _watcher is not None or sys.platform != "linux" or not shutil.which("pactl"):
        return

    def _run():
        global _idle_since
        while True:
            time.sleep(WATCH_EVERY)
            try:
                if not _ec_modules() or _output is None:
                    _idle_since = None
                    continue
                ids = _sink_ids()
                if _playing_into_canceller(sink_inputs(), ids) or (keep_open() and not is_asleep()):
                    _idle_since = None
                    if _parked:
                        log("echo cancel: something is playing, unparking")
                        output_needed(log)
                    continue
                if _parked:
                    continue
                now = time.monotonic()
                if _idle_since is None:
                    _idle_since = now
                if is_asleep():
                    park_output(log, "asleep")
                elif now - _idle_since >= PARK_AFTER:
                    park_output(log, f"nothing played for {PARK_AFTER:.0f}s")
            except (subprocess.SubprocessError, OSError):
                pass  # pipewire restarting; try again next round
            except Exception as e:
                log(f"echo cancel: watcher: {type(e).__name__}: {e}")

    _watcher = threading.Thread(target=_run, daemon=True, name="aec-park")
    _watcher.start()


MODES = ("off", "xvf", "pipewire")


def apply_mode(mode: str, output_sink: str = "", log=print, level: float = 1.0):
    """Switch echo cancellation between off, the XVF3800's own canceller (fed a copy of the playback)
    and PipeWire's. The mode not in use is torn down first, so the two never both hold the output."""
    if mode not in MODES:
        log(f"echo cancel: unknown mode '{mode}', expected one of {', '.join(MODES)}; leaving it off")
        mode = "off"
    if sys.platform != "linux" or not shutil.which("pactl"):
        if mode != "off":
            log("echo cancel: needs linux with pulseaudio or pipewire-pulse (pactl), skipping")
        return
    try:
        if mode != "pipewire":
            _apply_pipewire(False, output_sink, log)
        if mode != "xvf":
            apply(False, output_sink, log)
        if mode == "xvf":
            apply(True, output_sink, log, level)
        elif mode == "pipewire":
            _apply_pipewire(True, output_sink, log)
    except (subprocess.SubprocessError, OSError) as e:
        detail = getattr(e, "stderr", "") or e
        log(f"echo cancel: pactl failed: {str(detail).strip()}")


def input_device(mode: str, configured: str) -> str:
    """The mic device the speaker should open: PipeWire's cancelled source under that mode (through
    the "pulse" device, which follows the default source), else whatever is configured."""
    return "pulse" if mode == "pipewire" else configured
