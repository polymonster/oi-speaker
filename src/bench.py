"""A debug bench: record the mic as the wake word model hears it, then play a clip back through any
wake word model and any transcribe engine, timed, to compare them on the same audio.

Kept free of speaker imports so speaker.py can feed the recorder from its audio loop; web.py
hands in what it needs from the speaker (the loaded model, the offload workers)."""
import glob
import os
import threading
import time
from collections import deque, OrderedDict

import numpy as np
import scipy.io.wavfile as wavfile
from scipy.signal import resample_poly

import backends
import transcribe

BENCH_DIR = "training/bench"
WAKE_MODEL_DIR = "models/openwakeword"
SAMPLE_RATE = 16000
WAKE_CHUNK = 1280  # 80ms, as the live wake listen reads it
WAKE_WINDOW = 5  # matches _listen_for_wake's score window
MAX_RECORD_SECONDS = 120
TRANSCRIBE_RUNS = 2  # the first run of a model is often slower; the second shows it warm
LOADED_CACHE_SIZE = 1  # extra transcribe models kept loaded between runs — a pi has little memory spare


class Recorder:
    """Collects live mic frames (16 kHz int16, after resampling) between start() and stop(). Fed
    from the audio loop, so it only hears anything while the speaker is awake and listening."""

    def __init__(self):
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] | None = None
        self._samples = 0

    @property
    def active(self) -> bool:
        return self._chunks is not None

    @property
    def seconds(self) -> float:
        return self._samples / SAMPLE_RATE

    def start(self):
        with self._lock:
            self._chunks = []
            self._samples = 0

    def append(self, samples: np.ndarray):
        with self._lock:
            if self._chunks is None or self._samples >= MAX_RECORD_SECONDS * SAMPLE_RATE:
                return
            self._chunks.append(samples.copy())
            self._samples += len(samples)

    def stop(self) -> np.ndarray:
        with self._lock:
            chunks, self._chunks = self._chunks or [], None
        return np.concatenate(chunks) if chunks else np.array([], dtype=np.int16)


recorder = Recorder()
_run_lock = threading.Lock()  # one bench at a time: two would only time each other
_loaded: OrderedDict = OrderedDict()  # engine id -> Transcribe, the extra models loaded for the bench


def save_clip(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
    """Write `audio` into the bench folder as 16 kHz mono int16, returning its file name."""
    audio = to_16k_mono(audio, sample_rate)
    os.makedirs(BENCH_DIR, exist_ok=True)
    name = f"{int(time.time() * 1000)}.wav"
    wavfile.write(os.path.join(BENCH_DIR, name), SAMPLE_RATE, audio)
    return name


def to_16k_mono(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Whatever a wav file held, as the 16 kHz mono int16 the models take."""
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if audio.dtype.kind == "f":
        audio = audio * 32767.0
    elif audio.dtype == np.int32:
        audio = audio / 65536.0
    elif audio.dtype == np.uint8:
        audio = (audio.astype(np.float32) - 128.0) * 256.0
    audio = np.asarray(audio, dtype=np.float32)
    if sample_rate != SAMPLE_RATE:
        g = np.gcd(int(sample_rate), SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, int(sample_rate) // g)
    return np.clip(audio, -32768, 32767).astype(np.int16)


def load_clip(path: str) -> np.ndarray:
    rate, audio = wavfile.read(path)
    return to_16k_mono(audio, rate)


def wake_models() -> list[str]:
    """Every wake word model on the box, the live one first — older ones kept in subfolders (prev/)
    can be compared against it."""
    paths = sorted(glob.glob(os.path.join(WAKE_MODEL_DIR, "**", "*.onnx"), recursive=True))
    live = os.path.join(WAKE_MODEL_DIR, "oi_speaker.onnx")
    return sorted(paths, key=lambda p: p != live)


def run_wake(model_path: str, audio: np.ndarray, threshold: float, triggers: int) -> dict:
    """Feed the clip through a fresh copy of the wake word model in live-sized chunks, with the
    live trigger rule. A fresh model so the bench never disturbs the state of the one listening."""
    from openwakeword.model import Model
    if model_path not in wake_models():
        raise ValueError(f"no wake model {model_path}")
    started = time.perf_counter()
    model = Model(inference_framework="onnx", wakeword_models=[model_path], vad_threshold=0.5,
                  enable_speex_noise_suppression=False)
    load_ms = (time.perf_counter() - started) * 1000

    pad = (-len(audio)) % WAKE_CHUNK
    padded = np.concatenate([audio, np.zeros(pad, dtype=np.int16)])
    window = deque(maxlen=WAKE_WINDOW)
    scores, trigger_at, predict_s = [], None, 0.0
    for i in range(0, len(padded), WAKE_CHUNK):
        started = time.perf_counter()
        prediction = model.predict(padded[i:i + WAKE_CHUNK])
        predict_s += time.perf_counter() - started
        score = float(max(prediction.values())) if prediction else 0.0
        scores.append(round(score, 3))
        window.append(score > threshold)
        if trigger_at is None and sum(window) >= triggers:
            trigger_at = (i + WAKE_CHUNK) / SAMPLE_RATE
    peak = int(np.argmax(scores)) if scores else 0
    return {
        "model": os.path.relpath(model_path, WAKE_MODEL_DIR),
        "load_ms": round(load_ms, 1),
        "ms_per_chunk": round(predict_s * 1000 / max(1, len(scores)), 2),
        "peak": scores[peak] if scores else 0.0,
        "peak_at": round((peak + 1) * WAKE_CHUNK / SAMPLE_RATE, 2),
        "trigger_at": trigger_at,
        "threshold": threshold,
        "triggers": triggers,
        "scores": scores,
    }


def engines(loaded_model, workers: list[tuple[str, str]], openai_key: str | None) -> list[dict]:
    """The transcribe engines the bench can time: the model loaded now, each other speaker on the
    network, and every model each installed backend offers, loaded on demand."""
    out = []
    if loaded_model is not None and loaded_model.backend != "worker":
        out.append({"id": "loaded", "label": f"loaded: {loaded_model.describe()}"})
    for name, url in workers:
        out.append({"id": f"worker:{url}", "label": f"worker: {name}"})
    for backend in backends.installed(transcribe.BACKENDS):
        try:
            options = transcribe.backend_options(backend, openai_key)
        except Exception:
            continue
        model_option = next((o for o in options if o["key"] == "model"), None)
        for model in (model_option["choices"] if model_option else []):
            out.append({"id": f"load:{backend}:{model}", "label": f"{backend} {model}"})
    return out


def _load_engine(engine_id: str, openai_key: str | None, log) -> tuple[object, float | None]:
    """A Transcribe for a load:<backend>:<model> engine and how long it took to load, None when it
    was already loaded from an earlier run."""
    if engine_id in _loaded:
        _loaded.move_to_end(engine_id)
        return _loaded[engine_id], None
    _, backend, model = engine_id.split(":", 2)
    options = dict(transcribe.DEFAULT_OPTIONS[backend], model=model)
    # the rest of the options as the backend would default them on this box (cuda where there is one)
    for o in transcribe.backend_options(backend, openai_key):
        if o["key"] == "model":
            continue
        default = o["default"]
        if o.get("depends_on"):
            default = default.get(options.get(o["depends_on"]), next(iter(default.values()), None))
        options[o["key"]] = default
    while len(_loaded) >= LOADED_CACHE_SIZE:
        _loaded.popitem(last=False)  # dropped before the next loads, so two never share the memory
    started = time.perf_counter()
    model_obj = transcribe.Transcribe(backend, options, api_key=openai_key if backend == "openai" else None, log=log)
    load_ms = (time.perf_counter() - started) * 1000
    _loaded[engine_id] = model_obj
    return model_obj, load_ms


def run_transcribe(engine_id: str, audio: np.ndarray, loaded_model, openai_key: str | None, log) -> dict:
    """Transcribe the clip TRANSCRIBE_RUNS times on one engine, timing each."""
    load_ms = None
    if engine_id == "loaded":
        if loaded_model is None:
            raise ValueError("no transcribe model loaded")
        label, fn = loaded_model.describe(), loaded_model.transcribe
    elif engine_id.startswith("worker:"):
        url = engine_id.split(":", 1)[1]
        label, fn = f"worker {url}", lambda a: transcribe.remote(url, a)
    elif engine_id.startswith("load:"):
        model_obj, load_ms = _load_engine(engine_id, openai_key, log)
        label, fn = model_obj.describe(), model_obj.transcribe
    else:
        raise ValueError(f"unknown engine {engine_id}")
    runs_ms, text = [], ""
    for _ in range(TRANSCRIBE_RUNS):
        started = time.perf_counter()
        text = fn(audio)
        runs_ms.append(round((time.perf_counter() - started) * 1000, 1))
    return {"engine": label, "load_ms": None if load_ms is None else round(load_ms, 1),
            "runs_ms": runs_ms, "text": (text or "").strip()}


def run(audio: np.ndarray, wake_paths: list[str], engine_ids: list[str], threshold: float, triggers: int,
        loaded_model, openai_key: str | None, log=print) -> dict:
    """The whole bench on one clip. Raises RuntimeError when another bench is already running."""
    if not _run_lock.acquire(blocking=False):
        raise RuntimeError("a bench is already running")
    try:
        result = {"seconds": round(len(audio) / SAMPLE_RATE, 2), "wake": [], "transcribe": []}
        for path in wake_paths:
            try:
                result["wake"].append(run_wake(path, audio, threshold, triggers))
            except Exception as e:
                result["wake"].append({"model": path, "error": f"{type(e).__name__}: {e}"})
        for engine_id in engine_ids:
            try:
                result["transcribe"].append(run_transcribe(engine_id, audio, loaded_model, openai_key, log))
            except Exception as e:
                result["transcribe"].append({"engine": engine_id, "error": f"{type(e).__name__}: {e}"})
        log(f"bench: {result['seconds']}s clip, {len(wake_paths)} wake model(s), {len(engine_ids)} transcribe engine(s)")
        return result
    finally:
        _run_lock.release()
