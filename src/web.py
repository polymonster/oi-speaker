import asyncio
import wave
import os
import re
import io
import struct
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import socket
import tomllib
import tomli_w
import httpx
import numpy as np
import scipy.io.wavfile as wavfile
from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from zeroconf import ServiceInfo
from zeroconf.asyncio import AsyncServiceBrowser, AsyncZeroconf

import alarms
import audio_diag
import backends
import bench
import speaker as spk
import sysinfo
import transcribe
import voice

STATIC_DIR = Path(__file__).resolve().parent / "static"
CONFIG_PATH = Path("config.toml")

_MDNS_TYPE = "_oi-speaker._tcp.local."

# swappable models: config section -> (module, ctx attribute)
_MODEL_KINDS = {
    "transcribe": (transcribe, "transcribe_model"),
    "voice": (voice, "voice_model"),
}


class SpeakRequest(BaseModel):
    text: str


class ResolveRequest(BaseModel):
    url: str


class SyncConfigRequest(BaseModel):
    peer_name: str


class LevelsEnableRequest(BaseModel):
    enabled: bool


class LlmTestRequest(BaseModel):
    provider: str
    model: str
    api_key: str = ""
    api_base: str = ""
    followup_model: str = ""
    effort: str = "low"


_peers_lock = threading.Lock()
_peers: dict[str, dict] = {}  # keyed by room name
_zeroconf: AsyncZeroconf | None = None
_browser: AsyncServiceBrowser | None = None


def _local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "unknown"


def _peer_list() -> list[dict]:
    with _peers_lock:
        return [dict(p) for p in _peers.values()]


class _PeerListener:
    """AsyncServiceBrowser callback handler."""

    def add_service(self, zc, type_: str, name: str) -> None:
        info = ServiceInfo(type_, name)
        if not info.load_from_cache(zc):
            return
        peer_name = name.replace(f".{_MDNS_TYPE}", "")
        ip = socket.inet_ntoa(info.addresses[0]) if info.addresses else None
        props = {k.decode(): v.decode() for k, v in info.properties.items()}
        with _peers_lock:
            _peers[peer_name] = {
                "name": peer_name,
                "ip": ip,
                "port": info.port,
                "online": True,
                "props": props,
            }

    def remove_service(self, zc, type_: str, name: str) -> None:
        peer_name = name.replace(f".{_MDNS_TYPE}", "")
        with _peers_lock:
            if peer_name in _peers:
                _peers[peer_name]["online"] = False

    def update_service(self, zc, type_: str, name: str) -> None:
        self.add_service(zc, type_, name)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _zeroconf, _browser

    with open(CONFIG_PATH, "rb") as f:
        _cfg = tomllib.load(f)
    net = _cfg.get("network", {})
    my_name: str = net.get("name", "oi-speaker")
    my_port: int = backends.number(net.get("port"), 8000, int)
    my_ip: str = _local_ip()

    _zeroconf = AsyncZeroconf()
    _svc_name = f"{my_name}.{_MDNS_TYPE}"
    info = ServiceInfo(
        _MDNS_TYPE,
        _svc_name,
        addresses=[socket.inet_aton(my_ip)],
        port=my_port,
        properties={"name": my_name, "role": "worker" if "--worker" in sys.argv else "speaker"},
    )
    await _zeroconf.async_register_service(info)
    _browser = AsyncServiceBrowser(_zeroconf.zeroconf, _MDNS_TYPE, _PeerListener())

    spk.start(peers=_peer_list)
    yield

    spk.shutdown()
    await _browser.async_cancel()
    await _zeroconf.async_unregister_service(info)
    await _zeroconf.async_close()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
# so the alarms page can preview a sound in the browser
app.mount("/sounds/alarms", StaticFiles(directory=alarms.ALARM_SOUND_DIR, check_dir=False), name="alarm-sounds")


class ChatRequest(BaseModel):
    text: str


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/chat")
async def chat(req: ChatRequest):
    entry = {"role": "user", "text": req.text}
    spk.chat_history.append(entry)
    spk._save_history(spk.CHAT_HISTORY_PATH, entry)
    spk.start_perf_timer()
    loop = asyncio.get_event_loop()
    state = await loop.run_in_executor(None, spk.query_llm, req.text)
    return {"response": f"[{state.value}]"}


@app.get("/history")
async def history():
    return spk.chat_history


@app.get("/play-history")
async def play_history(limit: int = 100):
    return spk._load_history(spk.PLAY_HISTORY_PATH, limit)


@app.get("/audio-devices")
async def audio_devices():
    return spk.enumerate_audio_devices()


# the settings form is generated from whatever keys config.toml happens to hold, so a runtime-tunable
# key added after a box was set up is unreachable from the web UI — the only place to add it is the
# config file the UI exists to avoid editing. surface these whether or not they are on disk; saving
# writes them back. keep in step with apply_audio_settings()
_AUDIO_DEFAULTS = {"duck_volume": 0, "mono_output": False, "aec_mode": "off", "aec_output_sink": "", "aec_reference_level": 1.0}

@app.get("/settings")
async def get_settings():
    with open(CONFIG_PATH, "rb") as f:
        cfg = tomllib.load(f)
    # also fills meta.confidential with the vendor key paths
    spk.migrate_llm_config(cfg)
    transcribe.migrate_config(cfg)
    voice.migrate_config(cfg)
    audio = cfg.setdefault("audio", {})
    # aec_reference (on/off for the xvf canceller) became aec_mode: off, xvf or pipewire
    if "aec_reference" in audio:
        legacy = audio.pop("aec_reference")
        audio.setdefault("aec_mode", "xvf" if legacy else "off")
    for key, default in _AUDIO_DEFAULTS.items():
        audio.setdefault(key, default)
    cfg.setdefault("library", {}).setdefault("paths", [])
    cfg.setdefault("training", {}).setdefault("record", "off")
    return cfg


@app.post("/settings")
async def update_settings(settings: dict[str, Any] = Body(...)):
    spk.migrate_llm_config(settings)
    transcribe.migrate_config(settings)
    voice.migrate_config(settings)
    with open(CONFIG_PATH, "wb") as f:
        f.write(tomli_w.dumps(settings).encode())
    spk.apply_audio_settings(settings)
    spk.apply_training_settings(settings)
    spk.apply_llm_settings(settings)
    spk.apply_transcribe_settings(settings)
    spk.apply_voice_settings(settings)
    spk.apply_library_settings(settings)
    spk.apply_network_settings(settings)
    return {"ok": True}


@app.get("/llm/providers")
async def llm_providers():
    return {"providers": spk.PROVIDERS, "efforts": spk.LLM_EFFORTS}


@app.get("/llm/models")
async def llm_models(provider: str, api_base: str = ""):
    if provider != "ollama":
        return spk.list_llm_models(provider)
    # local models are whatever has been pulled, which no registry can know
    base = (api_base or spk.PROVIDERS["ollama"]["default_api_base"]).rstrip("/")
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"{base}/api/tags", timeout=5.0)
            resp.raise_for_status()
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"ollama unreachable at {base}: {e}")
    return [f"ollama_chat/{m['name']}" for m in resp.json().get("models", [])]


@app.post("/llm/test")
async def llm_test(req: LlmTestRequest):
    loop = asyncio.get_event_loop()
    error = await loop.run_in_executor(None, spk.test_llm, req.provider, req.model, req.api_key, req.api_base,
                                     req.followup_model, req.effort)
    return {"ok": error is None, "error": error}


@app.get("/backends/{kind}")
async def model_backends(kind: str, backend: str = ""):
    """Installed backends for transcribe or voice, and the options `backend` (default: the
    configured one) supports on this machine — the choices depend on what is installed and whether
    there is a gpu."""
    if kind not in _MODEL_KINDS:
        raise HTTPException(status_code=404, detail=f"no model kind '{kind}'")
    module, attr = _MODEL_KINDS[kind]
    with open(CONFIG_PATH, "rb") as f:
        cfg = module.migrate_config(tomllib.load(f))
    backend = backend or cfg[kind]["backend"]
    installed = backends.installed(module.BACKENDS)
    model = getattr(spk.ctx, attr) if spk.ctx else None
    options = []
    if backend in installed:
        loop = asyncio.get_event_loop()
        # openai lists its models over the network, the others probe the gpu
        options = await loop.run_in_executor(None, module.backend_options, backend, backends.openai_key(cfg))
    return {
        "backends": {name: {"label": b["label"], "extra": b["extra"], "available": name in installed}
                     for name, b in module.BACKENDS.items()},
        "backend": backend,
        "options": options,
        "active": model.describe() if model else None,
        "worker_url": model.worker_url if model else None,
        # under --offload, where calls go in order: the workers that outscore this node, then itself
        "offload": spk._offload.status()[kind] if spk._offload else None,
    }


def _clock() -> alarms.AlarmClock:
    if spk._clock is None:
        raise HTTPException(status_code=503, detail="no alarms on a worker")
    return spk._clock


@app.get("/alarms")
async def get_alarms():
    return {**_clock().data(), "sounds": alarms.list_sounds(), "snooze_minutes": alarms.SNOOZE_MINUTES}


@app.post("/alarms")
async def update_alarms(data: dict[str, Any] = Body(...)):
    """The whole list as the alarms page edited it. Returns it as stored, with ids filled in."""
    return _clock().replace(data)


# training recordings: listed, played, sorted and fetched from here, so neither the web ui nor
# training/sync.py needs a second server on the speaker
_CLIP_NAME = re.compile(r"^[\w.-]+\.wav$")


def _clip_dirs() -> dict[str, str]:
    """The training recordings plus the bench's own clips."""
    return {**spk.RECORD_DIRS, "bench": bench.BENCH_DIR}


def _clip_path(kind: str, name: str) -> Path:
    """The file for a recording, refusing anything outside the recordings folders."""
    folder = _clip_dirs().get(kind)
    if folder is None or not _CLIP_NAME.match(name):
        raise HTTPException(status_code=404, detail="no such recording")
    root = Path(folder).resolve()
    path = (root / name).resolve()
    if path.parent != root:
        raise HTTPException(status_code=404, detail="no such recording")
    return path


def _clip_seconds(path: Path) -> float | None:
    try:
        with wave.open(str(path)) as w:
            return round(w.getnframes() / w.getframerate(), 2)
    except (OSError, wave.Error, ZeroDivisionError):
        return None


@app.get("/recordings")
def recordings(kind: str = "", limit: int = 0):
    """{kind: [{name, bytes, seconds, mtime}]}, newest first. `kind` narrows it to one folder, `limit`
    to the newest few (0 for all, which is what sync wants)."""
    out = {}
    # bench clips only when asked for by name: training/sync.py lists everything to fetch training data
    for k, folder in (_clip_dirs() if kind else spk.RECORD_DIRS).items():
        if kind and k != kind:
            continue
        root = Path(folder)
        files = sorted((p for p in root.glob("*.wav") if p.is_file()), key=lambda p: p.stat().st_mtime, reverse=True) \
            if root.is_dir() else []
        total = len(files)
        if limit > 0:
            files = files[:limit]
        out[k] = {"total": total, "clips": [{"name": p.name, "bytes": p.stat().st_size, "mtime": int(p.stat().st_mtime),
                                            "seconds": _clip_seconds(p)} for p in files]}
    return out


@app.get("/recordings/{kind}/{name}")
def recording(kind: str, name: str):
    path = _clip_path(kind, name)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="no such recording")
    return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "no-store"})


class MoveRequest(BaseModel):
    to: str


@app.post("/recordings/{kind}/{name}/move")
def move_recording(kind: str, name: str, req: MoveRequest):
    """Sort a clip into another folder, eg. a wake into positives or false_positives."""
    src = _clip_path(kind, name)
    dst = _clip_path(req.to, name)
    if not src.is_file():
        raise HTTPException(status_code=404, detail="no such recording")
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.replace(src, dst)
    return {"ok": True, "kind": req.to, "name": name}


@app.delete("/recordings/{kind}/{name}")
def delete_recording(kind: str, name: str):
    path = _clip_path(kind, name)
    if path.is_file():
        path.unlink()
    return {"ok": True}


# the debug bench: record the mic, then time the wake word and transcribe models on a clip
def _bench_workers() -> list[tuple[str, str]]:
    """Other speakers online, which can each transcribe over rpc."""
    with _peers_lock:
        return [(p["name"], f"http://{p['ip']}:{p['port']}") for p in _peers.values()
                if p["online"] and p["ip"] and p["name"] != spk._node_name]


def _openai_key() -> str | None:
    with open(CONFIG_PATH, "rb") as f:
        return backends.openai_key(tomllib.load(f))


@app.get("/bench")
def bench_status(full: bool = True):
    """What the bench can run, and whether it is recording. full=false is only the recording state,
    for polling — listing the engines imports the backends and asks openai for its models."""
    status = {
        "recording": bench.recorder.active,
        "seconds": round(bench.recorder.seconds, 1),
        "max_seconds": bench.MAX_RECORD_SECONDS,
        "asleep": spk.is_asleep(),
    }
    if not full:
        return status
    loaded = spk.ctx.transcribe_model if spk.ctx else None
    return {
        **status,
        "wake_models": [{"path": p, "label": os.path.relpath(p, bench.WAKE_MODEL_DIR)} for p in bench.wake_models()],
        "engines": bench.engines(loaded, _bench_workers(), _openai_key()),
        "threshold": spk.ctx.wake_threshold if spk.ctx else 0.5,
        "triggers": spk.ctx.wake_triggers if spk.ctx else 1,
    }


class BenchRecordRequest(BaseModel):
    recording: bool


@app.post("/bench/record")
def bench_record(req: BenchRecordRequest):
    """Start or stop recording the mic, as the wake word model hears it. Stopping saves the clip."""
    if req.recording:
        if spk.ctx is None or spk.ctx.worker_mode:
            raise HTTPException(status_code=503, detail="no mic on a worker")
        bench.recorder.start()
        spk.log("bench: recording the mic")
        return {"recording": True}
    audio = bench.recorder.stop()
    if not len(audio):
        return {"recording": False, "name": None, "seconds": 0}
    name = bench.save_clip(audio)
    spk.log(f"bench: saved {name} ({len(audio) / bench.SAMPLE_RATE:.1f}s)")
    return {"recording": False, "name": name, "seconds": round(len(audio) / bench.SAMPLE_RATE, 2)}


@app.post("/bench/upload")
async def bench_upload(audio: UploadFile = File(...)):
    """A wav recorded elsewhere, converted to 16 kHz mono and kept with the bench clips."""
    try:
        rate, data = wavfile.read(io.BytesIO(await audio.read()))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"not a wav file: {e}")
    name = bench.save_clip(data, rate)
    return {"name": name}


class BenchRunRequest(BaseModel):
    kind: str
    name: str
    wake_models: list[str] = []
    engines: list[str] = []


@app.post("/bench/run")
def bench_run(req: BenchRunRequest):
    path = _clip_path(req.kind, req.name)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="no such recording")
    loaded = spk.ctx.transcribe_model if spk.ctx else None
    try:
        result = bench.run(bench.load_clip(str(path)), req.wake_models, req.engines,
                           spk.ctx.wake_threshold if spk.ctx else 0.5, spk.ctx.wake_triggers if spk.ctx else 1,
                           loaded, _openai_key(), log=spk.log)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"kind": req.kind, "name": req.name, **result}


@app.get("/library")
async def library_status():
    if spk._library is None:
        raise HTTPException(status_code=503, detail="no library on a worker")
    return spk._library.status()


@app.post("/library/rescan")
async def library_rescan():
    """Walk the music folders now, for files added since the last scan."""
    if spk._library is None:
        raise HTTPException(status_code=503, detail="no library on a worker")
    spk._library.rescan()
    return {"ok": True}


@app.post("/stop")
async def stop():
    """The player bar's stop button: the music and anything ringing."""
    spk.stop_playback()
    spk._alarms.stop()
    spk._interval.stop()
    return {"ok": True}


# plain defs from here: reading and setting the volume shells out (pactl, osascript) or talks COM
@app.get("/controls")
def controls():
    """What the player bar shows: volume, now playing and whether the speaker is asleep."""
    out = {"speaker": spk.ctx is not None, "asleep": spk.is_asleep(), "volume": None, "muted": None,
           "now_playing": None, "interval": spk._interval.status()}
    try:
        out["volume"], out["muted"] = spk._get_system_volume()
    except Exception:
        pass  # a box with no volume control just shows no slider
    try:
        out["now_playing"] = spk.now_playing_info()
    except Exception:
        pass
    return out


class PauseRequest(BaseModel):
    paused: bool


@app.post("/pause")
async def pause(req: PauseRequest):
    """The player bar's play / pause button."""
    if req.paused:
        spk.pause_playback()
    else:
        spk.resume_playback()
    return {"ok": True}


class SkipRequest(BaseModel):
    steps: int


@app.post("/skip")
async def skip(req: SkipRequest):
    """The player bar's previous / next buttons."""
    return {"result": spk.skip(req.steps)}


class VolumeRequest(BaseModel):
    level: int | None = None
    muted: bool | None = None


@app.post("/volume")
def volume(req: VolumeRequest):
    if req.level is not None:
        spk._set_system_volume(level=max(0, min(100, req.level)))
    if req.muted is not None:
        spk.set_mute(req.muted)
    level, muted = spk._get_system_volume()
    return {"volume": level, "muted": muted}


class SleepRequest(BaseModel):
    asleep: bool


@app.post("/sleep")
def sleep(req: SleepRequest):
    if req.asleep:
        spk.go_to_sleep("web ui")
    else:
        spk.wake_up("web ui")
    return {"asleep": spk.is_asleep()}


@app.get("/logs")
async def logs(since: int = 0):
    return spk.get_log_lines(since)


@app.get("/levels")
async def levels(since: int = -1, marker_since: int = -1):
    # empty in --worker mode, where there is no audio thread to fill the buffer
    return spk.get_level_frames(since, marker_since)


@app.get("/levels/audio.wav")
def levels_audio():
    """The last 30s of mic audio while timeline capture is on: what the wake word model hears."""
    audio = spk._levels.audio()
    buf = io.BytesIO()
    wavfile.write(buf, spk.TARGET_SAMPLE_RATE, audio)
    return Response(buf.getvalue(), media_type="audio/wav",
                    headers={"Content-Disposition": 'inline; filename="mic.wav"', "Cache-Control": "no-store"})


@app.post("/levels/enable")
async def levels_enable(req: LevelsEnableRequest):
    """Timeline capture is off at every start — the web ui turns it on for a debugging session."""
    spk.set_levels_enabled(req.enabled)
    return {"enabled": req.enabled}


@app.get("/status")
async def status():
    with open(CONFIG_PATH, "rb") as f:
        _cfg = tomllib.load(f)
    port = backends.number(_cfg.get("network", {}).get("port"), 8000, int)
    return {
        "name": _cfg.get("network", {}).get("name", ""),
        "state": spk.ctx.speaker_state.value if spk.ctx else spk.SpeakerState.LISTEN_FOR_WAKE.value,
        "state_name": spk.ctx.speaker_state.name.lower() if spk.ctx else "starting",
        "playing": spk._player.active,
        "ip": _local_ip(),
        "port": port,
        # drawn as the reference lines on the timeline's detector lane
        "wake_threshold": spk.ctx.wake_threshold if spk.ctx else None,
        "vad_threshold": spk.ctx.vad.threshold if spk.ctx and spk.ctx.vad else None,
    }


# a plain def, so fastapi runs it on a worker thread: the vcgencmd and nvidia-smi lookups block
@app.get("/system")
def system():
    return sysinfo.snapshot()


@app.get("/audio-diagnostics")
def audio_diagnostics():
    """ALSA and PipeWire's view of the audio devices: what is open, and who holds it."""
    return audio_diag.report()


@app.get("/peers")
async def peers():
    with _peers_lock:
        return list(_peers.values())


@app.api_route("/speakers/{peer_name}/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
async def proxy(peer_name: str, path: str, request: Request):
    with _peers_lock:
        peer = _peers.get(peer_name)
    if not peer or not peer["online"]:
        raise HTTPException(status_code=404, detail=f"peer '{peer_name}' not found or offline")
    target = f"http://{peer['ip']}:{peer['port']}/{path}"
    async with httpx.AsyncClient() as client:
        resp = await client.request(
            method=request.method,
            url=target,
            params=dict(request.query_params),
            content=await request.body(),
            headers={k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")},
            timeout=10.0,
        )
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type", "application/json"),
    )


# ── RPC endpoints ────────────────────────────────────────────────────────────


def _wav_header(sample_rate: int, num_channels: int = 1, bits_per_sample: int = 16) -> bytes:
    # Streaming WAV header — data size set to max so clients don't need to seek.
    byte_rate = sample_rate * num_channels * bits_per_sample // 8
    block_align = num_channels * bits_per_sample // 8
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 0xFFFFFFFF, b"WAVE",
        b"fmt ", 16, 1, num_channels,
        sample_rate, byte_rate, block_align, bits_per_sample,
        b"data", 0xFFFFFFFF,
    )


@app.post("/rpc/transcribe")
async def rpc_transcribe(audio: UploadFile = File(...)):
    """Accept a WAV file and return the transcribed text."""
    if spk.ctx is None:
        raise HTTPException(status_code=503, detail="speaker not ready")
    spk.log("rpc: transcribing for remote caller")
    data = await audio.read()
    buf = io.BytesIO(data)
    sr, audio_array = wavfile.read(buf)
    if audio_array.ndim > 1:
        audio_array = audio_array.mean(axis=1)
    if audio_array.dtype in (np.float32, np.float64):
        audio_array = (audio_array * 32767).astype(np.int16)
    else:
        audio_array = audio_array.astype(np.int16)
    if sr != 16000:
        import soxr
        audio_array = (soxr.resample(audio_array.astype(np.float32) / 32767.0, sr, 16000) * 32767).astype(np.int16)
    loop = asyncio.get_event_loop()
    # this node's own model: the caller already chose us, passing it on could go round in a loop
    text, _ = await loop.run_in_executor(None, spk.transcribe_audio, audio_array, False)
    return {"text": text.strip()}


@app.get("/rpc/capabilities")
async def rpc_capabilities():
    """This node's name, models and per-service scores, polled by nodes running --offload."""
    return spk.capabilities()


@app.post("/rpc/speak")
async def rpc_speak(req: SpeakRequest):
    """Accept text and stream back a WAV audio response."""
    if spk.ctx is None:
        raise HTTPException(status_code=503, detail="speaker not ready")
    spk.log(f"rpc: speaking for remote caller: {req.text[:60]}")
    voice_model = spk.ctx.voice_model
    if voice_model is None or voice_model.sample_rate is None:
        raise HTTPException(status_code=503, detail="no voice model loaded")
    text = spk._strip_markdown(req.text)

    def generate():
        yield _wav_header(voice_model.sample_rate)
        for chunk in voice_model.stream(text):
            yield chunk.tobytes()

    return StreamingResponse(generate(), media_type="audio/wav")


# transcribe and voice too: which backends are installed, and whether there is a gpu, differs per box
_LOCAL_ONLY_SECTIONS = {"audio", "network", "transcribe", "voice", "library"}

@app.post("/rpc/sync-config")
async def rpc_sync_config(req: SyncConfigRequest):
    """Pull config from a peer and apply it locally, preserving audio + network sections."""
    with _peers_lock:
        peer = _peers.get(req.peer_name)
    if not peer or not peer["online"]:
        raise HTTPException(status_code=404, detail=f"peer '{req.peer_name}' not found or offline")
    async with httpx.AsyncClient() as client:
        resp = await client.get(f"http://{peer['ip']}:{peer['port']}/settings", timeout=10.0)
        resp.raise_for_status()
    remote_cfg: dict = resp.json()
    with open(CONFIG_PATH, "rb") as f:
        # migrated first, or whisper settings still under [inference] are lost with the remote's copy
        local_cfg = voice.migrate_config(transcribe.migrate_config(tomllib.load(f)))
    for section in _LOCAL_ONLY_SECTIONS:
        if section in local_cfg:
            remote_cfg[section] = local_cfg[section]
    with open(CONFIG_PATH, "wb") as f:
        f.write(tomli_w.dumps(remote_cfg).encode())
    spk.apply_llm_settings(remote_cfg)
    return {"ok": True}


@app.post("/rpc/resolve")
async def rpc_resolve(req: ResolveRequest):
    """Resolve a URL to a direct streamable URL (YouTube via yt-dlp, others pass through)."""
    loop = asyncio.get_event_loop()
    try:
        resolved = await loop.run_in_executor(None, spk.resolve_url, req.url)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"url": resolved}


