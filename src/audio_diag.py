"""What the audio devices are doing, for the diagnostics page: ALSA's own view of every playback and
capture device (open or closed, which process holds it, at what rate), and PipeWire / PulseAudio's
view of the sinks, sources and the streams connected to them. Answers "why is the amp still on"."""
import glob
import os
import shutil
import subprocess
import sys

import aec_reference


def _read(path: str) -> str:
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ""


def _process(pid: str) -> str:
    return _read(f"/proc/{pid}/comm").strip() or "?"


def alsa() -> list[dict]:
    """Every ALSA pcm from /proc/asound: card, direction, state and, while open, the holder."""
    out = []
    for card_dir in sorted(glob.glob("/proc/asound/card[0-9]*")):
        card_id = _read(os.path.join(card_dir, "id")).strip() or os.path.basename(card_dir)
        for pcm_dir in sorted(glob.glob(os.path.join(card_dir, "pcm*[pc]"))):
            direction = "playback" if pcm_dir.endswith("p") else "capture"
            for sub in sorted(glob.glob(os.path.join(pcm_dir, "sub*"))):
                status = _read(os.path.join(sub, "status"))
                entry = {"card": card_id, "device": os.path.basename(pcm_dir), "direction": direction,
                         "state": "closed"}
                if status.strip() and status.strip() != "closed":
                    for line in status.splitlines():
                        key, _, value = line.partition(":")
                        key, value = key.strip(), value.strip()
                        if key == "state":
                            entry["state"] = value
                        elif key == "owner_pid":
                            entry["pid"] = value
                            entry["process"] = _process(value)
                    hw = _read(os.path.join(sub, "hw_params"))
                    for line in hw.splitlines():
                        key, _, value = line.partition(":")
                        if key.strip() in ("format", "channels", "rate"):
                            entry[key.strip()] = value.strip().split(" ")[0]
                out.append(entry)
    return out


def _pactl(*args: str) -> str:
    return subprocess.run(["pactl", *args], check=True, capture_output=True, text=True, timeout=5).stdout


def _short(kind: str) -> list[dict]:
    rows = []
    for line in _pactl("list", "short", kind).splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            rows.append({"id": parts[0], "name": parts[1], "state": parts[-1] if len(parts) >= 5 else ""})
    return rows


def _streams(kind: str, target_key: str) -> list[dict]:
    """sink-inputs or source-outputs: who is connected to what, and whether it is corked."""
    streams, current, in_props = [], None, False
    header = "Sink Input #" if kind == "sink-inputs" else "Source Output #"
    for raw in _pactl("list", kind).splitlines():
        line = raw.strip()
        if line.startswith(header):
            current = {"id": line[len(header):], "target": None, "corked": False, "module": None, "props": {}}
            streams.append(current)
            in_props = False
        elif current is None:
            continue
        elif line.startswith(f"{target_key}:"):
            current["target"] = line.split(":", 1)[1].strip()
        elif line.startswith("Corked:"):
            current["corked"] = line.split(":", 1)[1].strip() == "yes"
        elif line.startswith("Owner Module:"):
            current["module"] = line.split(":", 1)[1].strip()
        elif line == "Properties:":
            in_props = True
        elif in_props and " = " in line:
            key, value = line.split(" = ", 1)
            current["props"][key] = value.strip('"')
    return streams


def _stream_name(s: dict) -> str:
    p = s["props"]
    app = p.get("application.name") or p.get("application.process.binary") or ""
    node = p.get("node.name") or p.get("media.name") or ""
    return f"{app} ({node})" if app and node and node != app else (app or node or f"#{s['id']}")


def pulse() -> dict | None:
    if not shutil.which("pactl"):
        return None
    try:
        sinks, sources = _short("sinks"), _short("sources")
        sink_names = {s["id"]: s["name"] for s in sinks}
        source_names = {s["id"]: s["name"] for s in sources}
        modules = [{"id": parts[0], "name": parts[1], "args": parts[2] if len(parts) > 2 else ""}
                   for parts in (l.split("\t") for l in _pactl("list", "short", "modules").splitlines())
                   if len(parts) >= 2 and parts[1] in ("module-echo-cancel", "module-combine-sink", "module-null-sink")]
        playing = [{"name": _stream_name(s), "to": sink_names.get(s["target"], s["target"]), "corked": s["corked"],
                    "module": s["module"]} for s in _streams("sink-inputs", "Sink")]
        recording = [{"name": _stream_name(s), "from": source_names.get(s["target"], s["target"]), "corked": s["corked"],
                      "module": s["module"]} for s in _streams("source-outputs", "Source")]
        return {
            "default_sink": _pactl("get-default-sink").strip(),
            "default_source": _pactl("get-default-source").strip(),
            "sinks": sinks,
            "sources": [s for s in sources if not s["name"].endswith(".monitor")],
            "playing": playing,
            "recording": recording,
            "modules": modules,
        }
    except (subprocess.SubprocessError, OSError) as e:
        return {"error": str(e)}


def report() -> dict:
    if sys.platform != "linux":
        return {"platform": sys.platform, "note": "audio device diagnostics need linux"}
    return {"platform": sys.platform, "alsa": alsa(), "pulse": pulse(), "canceller": aec_reference.status()}
