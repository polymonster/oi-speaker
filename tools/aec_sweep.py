"""Find the XVF3800 reference delay (AUDIO_MGR_SYS_DELAY) that cancels the most echo.

Tries each delay in turn while music plays and measures how much of it is left in the mic, using
the running speaker's timeline capture (the audio the wake word model gets, after the XVF3800's
processing). The quietest delay is the one where the echo canceller does best.

Run on the speaker while it is running, with music playing at a normal level and the room quiet:

    python tools/aec_sweep.py
    python tools/aec_sweep.py --delays 0 160 320 640 --settle 15
    python tools/aec_sweep.py --keep-best

The delay is in samples at 16 kHz (160 = 10 ms). The original delay is put back afterwards unless
--keep-best is given. Either way the array forgets it on power off: set it at start up to keep it.
"""

import argparse
import io
import json
import sys
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from xvf3800 import XVF3800  # noqa: E402

DEFAULT_DELAYS = [0, 80, 160, 320, 480, 640, 960, 1280, 1600]
SAMPLE_RATE = 16000


def _post(url: str, body: dict):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=5).read()


def _capture_enabled(base: str) -> bool:
    with urllib.request.urlopen(f"{base}/levels?since=-1&marker_since=-1", timeout=5) as resp:
        return bool(json.load(resp).get("enabled"))


def _set_capture(base: str, enabled: bool):
    _post(f"{base}/levels/enable", {"enabled": enabled})


def _mic_rms(base: str, seconds: float) -> float:
    """RMS of the last `seconds` of mic audio the speaker kept."""
    with urllib.request.urlopen(f"{base}/levels/audio.wav", timeout=10) as resp:
        data = resp.read()
    with wave.open(io.BytesIO(data)) as w:
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    audio = audio[-int(seconds * SAMPLE_RATE):].astype(np.float64)
    if not len(audio):
        raise RuntimeError("no mic audio captured yet: is the speaker running and listening?")
    return float(np.sqrt(np.mean(audio * audio)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8000", help="the speaker's web server")
    parser.add_argument("--delays", type=int, nargs="+", default=DEFAULT_DELAYS, help="delays to try, in samples at 16 kHz")
    parser.add_argument("--settle", type=float, default=12.0, help="seconds to let the canceller adapt to each delay")
    parser.add_argument("--measure", type=float, default=5.0, help="seconds of mic audio measured per delay (taken from the end of the settle time)")
    parser.add_argument("--keep-best", action="store_true", help="leave the best delay set instead of the original")
    args = parser.parse_args()
    if args.measure > args.settle:
        parser.error("--measure can't be longer than --settle")

    ring = XVF3800.open()
    if ring is None:
        sys.exit("XVF3800 not found (or no permission on the usb device)")

    original = ring.read("AUDIO_MGR_SYS_DELAY")[0]
    was_capturing = _capture_enabled(args.url)
    if not was_capturing:
        _set_capture(args.url, True)

    print(f"original delay {original}. keep the room quiet, with music playing, for "
          f"~{len(args.delays) * args.settle:.0f}s\n")
    print(f"{'delay':>6} {'ms':>6} {'left over rms':>14} {'converged':>10}")
    results = []
    try:
        for delay in args.delays:
            ring.write("AUDIO_MGR_SYS_DELAY", [delay])
            time.sleep(args.settle)
            rms = _mic_rms(args.url, args.measure)
            converged = ring.read("AEC_AECCONVERGED")[0]
            results.append((rms, delay))
            print(f"{delay:>6} {delay / SAMPLE_RATE * 1000:>6.0f} {rms:>14.0f} {'yes' if converged else 'no':>10}")
    finally:
        best = min(results)[1] if results else original
        keep = best if args.keep_best else original
        ring.write("AUDIO_MGR_SYS_DELAY", [keep])
        if not was_capturing:
            _set_capture(args.url, False)

    if results:
        quietest, loudest = min(results)[0], max(results)[0]
        print(f"\nbest delay {best} ({best / SAMPLE_RATE * 1000:.0f} ms)")
        if loudest and quietest > 0.8 * loudest:
            print("all within 20% of each other: timing isn't what is holding the canceller back")
        print(f"delay now {keep}" + ("" if args.keep_best else " (the original; --keep-best to leave the best one set)"))


if __name__ == "__main__":
    main()
