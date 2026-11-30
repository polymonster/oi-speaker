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
