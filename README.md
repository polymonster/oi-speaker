# oi-speaker

oi-speaker is a cutom build smart speaker and this is the software for it. I'm recroding progress on this project on [YouTube](https://www.youtube.com/watch?v=JSrJxNG3b2o), please check it out for more info!

## Supported Platforms

Currently under development, this has been tested on Raspberry Pi 5 and macOS. But should work on any platform that supports Python.

## Dependencies (Linux)

```bash
sudo apt-get install portaudio19-dev
sudo apt-get install libspeexdsp-dev
sudo apt-get install libmpv-dev
```

## Dependencies (macOS)

```bash
brew install portaudio
brew install mpv
```

### CUDA (GPU inference)

Install the [Cuda 12 Toolkit](https://developer.nvidia.com/cuda-12-0-0-download-archive) then:


## Python Version

Python version 3.11 is required, newer python versions (Python 3.13 that now ships with Raspberry Pi) are not supported, you need to roll back and install Python 3.11.

### Python 3.11 (Linux)

```bash
# Install build dependencies
sudo apt install -y make build-essential libssl-dev zlib1g-dev \
libbz2-dev libreadline-dev libsqlite3-dev wget curl llvm \
libncursesw5-dev xz-utils tk-dev libxml2-dev libxmlsec1-dev \
libffi-dev liblzma-dev

# Install pyenv
curl https://pyenv.run | bash
```

```bash
source ~/.bashrc
pyenv install 3.11
pyenv local 3.11
```

### Python 3.11 (macOS)

```bash
brew install python@3.11
python3.11 -m venv ~/oi-speaker-env
```

### Python 3.11 (Windows)

[Installer](https://www.python.org/ftp/python/3.11.0/python-3.11.0rc2-amd64.exe)

```bash
# use versions elector
py -3.11 -m pip
```

## Python Dependencies

Python deps are configured as part of the `pyproject.toml` setup your Python env and install as so:

```bash
python3.11 -m venv ~/oi-speaker-env
source ~/oi-speaker-env/bin/activate
pip install -e ".[whisper,piper]"
# optional cuda
pip install -e ".[whisper,piper,cuda]"
```

Speech to text and the voice are both pluggable: install the backends you want as extras, then pick
one of each per box in the web ui settings (or `[transcribe]` / `[voice]` in `config.toml`).
Changes apply on save, with no restart. Only installed backends are offered, and their options
(model, device, compute type...) are listed from what the machine actually supports. Models
download on first use.

### Speech to text

| backend | install | notes |
|---|---|---|
| `whisper` | `pip install -e ".[whisper]"` | [faster-whisper](https://github.com/SYSTRAN/faster-whisper), cpu or cuda |
| `parakeet` | `pip install -e ".[parakeet]"` | NVIDIA parakeet via [onnx-asr](https://github.com/istupakov/onnx-asr), no torch needed. cuda needs `onnxruntime-gpu` in place of `onnxruntime` |
| `openai` | nothing extra | cloud api, uses the openai key from `[llm.keys]` (or `OPENAI_API_KEY`) |

### Voice (text to speech)

| backend | install | notes |
|---|---|---|
| `piper` | `pip install -e ".[piper]"` | [piper](https://github.com/OHF-Voice/piper1-gpl), fast on cpu, voices are `.onnx` files in `models/piper/` (see [Downloading Models](#downloading-models)) |
| `kokoro` | `pip install -e ".[kokoro]"` | [Kokoro](https://github.com/thewh1teagle/kokoro-onnx) 82M on onnxruntime, close to piper's speed and noticeably more natural, ~50 built-in voices (`bm_george`, `bf_emma`... the first letter is the accent). Model and voices files go in `models/kokoro/` (see [Downloading Models](#downloading-models)) |
| `chatterbox` | `pip install -e ".[chatterbox]"` | [Chatterbox Turbo](https://github.com/resemble-ai/chatterbox), pulls in torch. Needs a gpu (cuda or apple `mps`) to keep up: on cpu a sentence takes ~2-5x its own length to synthesise. For cuda, install a cuda build of torch |
| `openai` | nothing extra | cloud api (`gpt-4o-mini-tts`, `tts-1`...), uses the openai key from `[llm.keys]`. `instructions` steers tone and accent on `gpt-4o-mini-tts` |

#### Kokoro voices

Kokoro ships 54 voices in one file, `models/kokoro/voices-v1.0.bin`, and the model is the same for
all of them. Pick one with `voice` under the kokoro backend in the settings tab (or
`[voice.kokoro] voice` in `config.toml`); it applies on save, with no restart. The name says what
it is:

- first letter, the accent: `a` American, `b` British (also `e` Spanish, `f` French, `h` Hindi,
  `i` Italian, `j` Japanese, `p` Portuguese, `z` Mandarin)
- second letter: `f` female, `m` male

| | female | male |
|---|---|---|
| British | `bf_alice` `bf_emma` `bf_isabella` `bf_lily` | `bm_daniel` `bm_fable` `bm_george` `bm_lewis` |
| American | `af_alloy` `af_aoede` `af_bella` `af_heart` `af_jessica` `af_kore` `af_nicole` `af_nova` `af_river` `af_sarah` `af_sky` | `am_adam` `am_echo` `am_eric` `am_fenrir` `am_liam` `am_michael` `am_onyx` `am_puck` `am_santa` |

The default is `bm_george`. Use the full `kokoro-v1.0.onnx` model rather than the int8 one: on cpu
the int8 model ran ~3.5x slower.

Chatterbox speaks in its built-in voice by default. To clone another, drop a clean recording of at
least 5 seconds into `models/chatterbox/` and pick it as the `reference` in settings.

### What to install where

A plain `pip install -e .` installs no local backend for either, only `openai` (litellm already
brings the openai sdk). With the default `whisper` and `piper` backends missing, the speaker logs it
and falls back to openai, so it needs an openai key in that case.

Extras combine. Everything, for a big node (a gpu box serving as a worker):

```bash
pip install -e ".[whisper,parakeet,piper,kokoro,chatterbox,cuda]"
```

Without a gpu, drop `cuda` (and `chatterbox`, which is too slow on cpu):
`pip install -e ".[whisper,parakeet,piper,kokoro]"`. A satellite started with `--worker-ip` hands both
transcription and speech to the worker and needs no backend installed, so `pip install -e .` is
enough there. One started with `--offload` still needs a backend, as its fallback when no worker
answers (see [Sharing the work between speakers](#sharing-the-work-between-speakers)).

### Recording canned lines

`tts-record` renders a line with the configured voice, for the clips in `sounds/`:

```bash
tts-record sounds/nudge/whats_up.wav "What's up?"
tts-record out.wav "Hello" --backend openai
tts-record out.wav "Hello" --voice models/piper/other-voice.onnx
```

## LED Ring (reSpeaker XVF3800)

`src/xvf3800.py` talks to the reSpeaker XVF3800 USB 4-Mic Array over its vendor USB control
interface — LED ring, direction of arrival, and the DSP tuning parameters. It is a vendored
and tidied copy of `python_control/xvf_host.py` from
[reSpeaker_XVF3800_USB_4MIC_ARRAY](https://github.com/respeaker/reSpeaker_XVF3800_USB_4MIC_ARRAY),
so no binaries or firmware from that repo are needed.

On Linux the control transfers need permission on the raw USB device, otherwise every command
fails with `usb.core.USBError: [Errno 13] Access denied`. `install-service.sh` installs the udev
rule for you; to do it standalone:

```bash
sudo cp setup/99-respeaker-xvf3800.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
sudo udevadm trigger --action=add --subsystem-match=usb
```

The rule is permanent — it re-applies on every boot and replug.

From the CLI (installed as `xvf3800`, or run the file directly):

```bash
xvf3800 --list                       # every supported command
xvf3800 VERSION
xvf3800 DOA_VALUE                    # angle 0-359, and whether speech is detected
xvf3800 LED_EFFECT --values 3        # 0 off, 1 breath, 2 rainbow, 3 solid, 4 doa, 5 ring
xvf3800 LED_COLOR --values 0xFF8800
xvf3800 LED_BRIGHTNESS --values 50
```

From Python:

```python
from xvf3800 import XVF3800

ring = XVF3800.open()   # None if the array isn't plugged in
if ring:
    ring.solid(0xFF8800)        # whole ring one colour
    ring.breathe(0x0000FF, 1)   # breathing, speed 1
    ring.ring([0xFF0000, 0x000000])  # per-LED colours, repeated around the 12 LEDs
    ring.doa_mode()             # firmware direction-of-arrival indicator (the boot default)
    ring.off()
```

The ring boots into rainbow and switches to DoA mode after ~2 seconds, so anything you set at
startup should be set after that.

## Echo Cancellation

So the speaker's own music, radio and speech don't wake it, pick an `aec_mode` in the settings tab
(or `[audio]` in `config.toml`). It applies on save. Linux with pipewire (or pulseaudio) only:

```toml
[audio]
output_device = "pulse"    # or "default", so speech is cancelled too
aec_mode = "pipewire"      # off, xvf or pipewire
# aec_output_sink = "hifiberry"   # only if the default sink isn't the one you hear
```

Either mode only cancels what the speaker itself plays. A TV or another device in the room isn't
part of it, so it still reaches the wake word model.

To hear how it fares, open the **diagnostics** tab, turn **capture on**, and press **listen**. It
plays the last 30 seconds of mic audio exactly as the wake word model got it.

### `pipewire`

PipeWire's echo-cancel module runs the WebRTC canceller on the Pi. Everything plays into its
`oi_ec_sink`, which passes it on to the real output and keeps it as the reference. The mic is
read from its `oi_ec_source`, with that reference taken out. It measures the delay between the
amp and the array itself, and follows their clocks drifting apart. Its own noise suppression and
gain control are off, since the XVF3800 already does both. It costs a few percent of a Pi 5 core.

In this mode the speaker reads the mic through the `pulse` device rather than straight off the
array, whatever `input_device` says. Switching mode reopens the mic between turns.

### `xvf`

The XVF3800 cancels echo using whatever the host plays to it over USB. This mode builds a combined
`oi_aec` sink that plays to both the real output and the array, and makes it the default. The
array's 3.5mm jack also gets the audio, so leave it unplugged.

The volume is set on the real output, after the split. `oi_aec` stays at 100%, and the array gets
`aec_reference_level` (0-1). A lower level makes the array's echo suppressor less aggressive: it
chops your voice less, and lets more of the music through. When the amp is on a different clock to
the array, as a HiFiBerry is, the array's canceller doesn't lock on, and the suppressor does all
the work.

To check whether it locks on, play some music and run `xvf3800 AEC_AECCONVERGED` (1 once it has).
To find the reference delay that cancels the most, run this while music plays in a quiet room:

```bash
python tools/aec_sweep.py               # puts the original delay back afterwards
python tools/aec_sweep.py --keep-best
```

The array's defaults, and how to put them back, are in `setup/xvf3800-defaults.md`.

## Downloading Models

Some of the dependencies require additional downloads

The openWakeWord download is required even though a custom wake word model ships in `models/` — it fetches the shared feature models (melspectrogram, embedding) and `silero_vad.onnx` into openWakeWord's own `resources/models` directory. Without it startup fails with `NO_SUCHFILE ... silero_vad.onnx`.

```bash
python -c "import openwakeword; openwakeword.utils.download_models()"
# piper voice, only with the piper backend installed
python -m piper.download --voice en_GB-northern_english_male-medium
# or
python -m piper.download_voices en_GB-northern_english_male-medium
```

Kokoro, only with the kokoro backend installed. `kokoro-v1.0.int8.onnx` (88MB) is also there for
small disks, though on cpu it ran ~3.5x slower than the full model:

```bash
mkdir -p models/kokoro
curl -L -o models/kokoro/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
curl -L -o models/kokoro/voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
```

## Language Model

The assistant talks to its LLM through [LiteLLM](https://docs.litellm.ai/docs/providers), so any vendor works. Pick one in the **settings** tab of the web ui under **llm**: choose the vendor, paste its API key, pick a model and a follow-up model, then hit **test**. Changes apply on save, with no restart.

The web ui offers Anthropic, OpenAI, Gemini, OpenRouter and Ollama. Any other LiteLLM provider works if you set it by hand in `config.toml`:

```toml
[llm]
provider = "anthropic"
model = "anthropic/claude-opus-5"
followup_model = "anthropic/claude-sonnet-5"
effort = "low"

[llm.keys]
anthropic = "sk-ant-..."
openai = ""
```

- Model names are LiteLLM `vendor/model` strings, e.g. `openai/gpt-5.5`, `gemini/gemini-3.5-flash`, `ollama_chat/qwen3`.
- Keys are stored per vendor, so you can switch back and forth. An empty key falls back to the vendor's usual environment variable (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, ...).
- For **Ollama**, set `api_base` (default `http://localhost:11434`) and choose a model that supports tool calling. The model list in the web ui comes from the models you have pulled.
- **Web search** uses Anthropic's built-in search on Anthropic. Other vendors get a local DuckDuckGo search tool that needs no key.
- Configs from before this change (with a single `anthropic_api_key`) are migrated automatically when loaded.

## Timers and Alarms

Ask for either by voice: "set a pasta timer for ten minutes", "wake me at seven on weekdays",
"what alarms have I got", "cancel the gym alarm". When one goes off it rings until you say the
wake word and **stop** or **snooze** (9 minutes). Saying the wake word quiets it while you talk, so
the request can be heard; if you ask for something else it rings on once the turn is over. "Stop"
silences the alarm only, any music playing keeps going. A named timer or labelled alarm is
announced by name after the first ring, and anything left ringing gives up after 10 minutes.

For exercise there is an interval timer: "twenty seconds on, ten off, eight rounds". It counts in
with three beeps and a rising tone for **start**, then beeps three times before each change: a
falling tone for **rest**, the rising one for the next start. After the last round it plays a short
fanfare and says it's done. Music keeps playing under it. "Stop", or the header's stop button, ends
it early. While it runs, the web ui header shows the phase, the round and the seconds left.

The **time** tab of the web ui is the alarm clock: add alarms, set the time, a label, the days
they repeat on (none for a one-off, which turns itself off once it has rung), the sound and whether
snooze is allowed, and pick the sound timers ring with. Each sound can be previewed in the
browser, and everything saves as you change it.

Alarms are kept in `alarms.json` next to `config.toml`, per speaker. The sounds are whatever is in
`sounds/alarms/`; drop in a `.wav`, `.mp3`, `.m4a`, `.ogg` or `.flac` and it is offered straight
away. They loop gaplessly, so a clip that loops cleanly in an audio editor loops cleanly here.

## Music Library

Music on a local disk (a USB drive, a folder of mp3s) can be searched and played by voice: "play
some dub techno", "put on Nevermind", "play the wedding folder", "shuffle my music", "next track",
"what's this?". Point the speaker at it in `config.toml`, or the settings tab of the web ui:

```toml
[library]
paths = ["/media/usb"]   # one or more folders, e.g. ["F:/"] on Windows
```

The folders are indexed on start: the tags are read with mutagen (artist, album, title, genre,
year), with the folder layout filling any gaps (`Artist - Album/04 - Title.mp3`). The first scan of
a big drive takes a while, ~90s for 14k tracks over USB; after that the index is cached in
`.library.json` and only new or changed files are read again, so a rescan is a second or two. It
rescans on its own when a folder appears or disappears (a drive plugged in or pulled out) and every
hour otherwise; `POST /library/rescan` does it now, and `GET /library` shows how many tracks it has.

The LLM searches the library first when asked for music, and falls back to YouTube and SoundCloud
when nothing matches. It can play an artist, album, track, genre or any folder on the drive, in order
or shuffled. A copy of an album in several folders is only played and offered once. With no
`[library]` paths set the library tools are not offered to the LLM at all.

## Running

```bash
speaker
```

### Sharing the work between speakers

Transcription and speech can run on a faster box instead of the speaker that heard you, either
pinned to one or chosen automatically:

```bash
speaker --worker-ip 192.168.1.247:8000   # always this worker; nothing loaded locally
speaker --offload                        # the fastest speaker on the network, else this one
```

With `--offload`, every speaker and worker found on the network (the same ones the speakers tab
lists) is asked for its score every 30 seconds — a request each, in the background, so choosing a
worker costs nothing per turn. Each call goes to the highest scoring node that beats this one; if
it fails (a connection that doesn't open within 1.5s, an error), the next is tried, and finally this
speaker's own model, which `--offload` still loads for exactly that. A node that failed is skipped
until the next poll. The settings tab shows the current order under transcribe and voice.

A node's score is per service. By default it is 1000 for a model on a gpu (`cuda` or `mps`) plus the
number of cpu cores, so a gpu box beats every Pi and a desktop's cpu beats a Pi's. Set it by hand
in `config.toml` to override that, for both services:

```toml
[network]
score = 1000
```

A node only serves what it runs itself: a `--worker-ip` satellite scores 0, and a call that
reaches a node is never passed on to another, so offloading can't go round in circles. Any node
answers, not only `--worker` ones, so a speaker on the gpu box serves the others too.

## Running as a Service (Linux)

The service is an instantiated systemd template so it works for any user without editing the file.

```bash
bash install-service.sh
```

This copies `setup/oi-speaker@.service` to `/etc/systemd/system/`, enables and starts `oi-speaker@<your-username>`.

Any args passed to the installer are appended to the speaker command line, so to offload inference:

```bash
bash install-service.sh --offload
# or pinned to one worker
bash install-service.sh --worker-ip 192.168.1.247:8000
```

The interpreter and args are written to `~/.config/oi-speaker/env` (`OI_SPEAKER_PYTHON` / `OI_SPEAKER_ARGS`) rather than baked into the unit — edit that file and `sudo systemctl restart oi-speaker@$USER` to change them without reinstalling. The installer picks up your active venv if one is sourced, otherwise `python3.11` from `PATH`.

Run the installer from the repo you want the service to use: it records that directory, your uid and the env file path in a drop-in at `/etc/systemd/system/oi-speaker@$USER.service.d/paths.conf`. These can't live in the template because systemd's `%h` and `%U` resolve against the service manager (ie. `/root` and `0`), not the `User=` the unit runs as.

The installer also runs `loginctl enable-linger`, and orders the unit after `user@<uid>.service`. Without this the speaker starts on boot but has no audio: `PULSE_SERVER` lives in `/run/user/<uid>`, which otherwise only exists while you're logged in.

Useful commands:

```bash
sudo systemctl restart oi-speaker@$USER
sudo systemctl status oi-speaker@$USER
sudo systemctl stop oi-speaker@$USER
journalctl -u oi-speaker@$USER -f
```

## Training

Training of the custom wake word is all in this repo, since the official training was fiddly to get working with its dependencies. Commands run from the repo root.

### Additional Dependencies

```bash
pip install -e ".[training]"
# or with cuda
pip install -e ".[training,cuda]"
```

The trainer uses openWakeWord's feature models (melspectrogram, embedding), which come with the
`download_models()` step in [Downloading Models](#downloading-models).

### Recording from the speaker

Pick a mode under **training → record** in the settings tab. It applies on save, with no
restart, so it can go on for an evening of TV and off again. Each mode saves wavs under
`training/training_data/recordings/`. The wake modes save the 4 seconds before each wake:

| record | flag | saves to | speaker |
|---|---|---|---|
| `wakes` | `--record-wakes` | `wakes/` | works as normal. Leave it on for a while, then sort the clips into `positives/` and `false_positives/` by hand |
| `false_positives` | `--record-negatives` | `false_positives/` | doesn't answer, every wake is taken to be false. For leaving on with the TV or radio going |
| `positives` | `--record-positives` | `positives/` | records each utterance it hears, no wake word needed |

The flags still work, and set the mode at start up when the setting is `off`. For a flag on a service, add it to `OI_SPEAKER_ARGS` in `~/.config/oi-speaker/env` and restart. 

The **diagnostics** tab lists the recordings under the console. Play each one, and sort a wake
into positives or false positives, or delete it, as you go. To copy them all to another machine
for training, run this there. It fetches through the speaker's web server, and only what is new:

```bash
python training/sync.py <speaker-ip>
python training/sync.py <speaker-ip> --kinds positives false_positives
``` Sync skips files that already exist locally, so clear
out clips on the speaker once they're sorted or they come back next time.

False positives go straight into `training/training_data/negative_samples/`. Positives need preprocessing first (below).

### Generate Negative Samples

Downloads LibriSpeech speech clips plus some noise/silence clips.

```bash
python training/download-negatives.py \
    --output_dir training/training_data/negative_samples \
    --n_clips 3000 \
    --cache_dir ~/librispeech_cache
```

### Generate Positive Samples

Piper TTS with randomised voice settings, to go alongside the recorded ones.

```bash
python training/generate-positives.py --count 200 --model models/piper/en_GB-northern_english_male-medium.onnx
```

### Preprocess Recorded Positives

The trainer wants one trimmed utterance per clip, so recordings go through `preprocess-positives.py` before
they go in `positive_samples/`. It splits on silence and trims each utterance. Write to a temp folder and
listen before copying across, as output files are named after the input and can overwrite.

```bash
# recorded positives (one or more utterances per file)
python training/preprocess-positives.py --input_dir training/training_data/recordings/positives --output_dir processed

# wake captures: the wake word is at the end of the 4s buffer, so only look at the last 2s
python training/preprocess-positives.py --input_dir training/training_data/recordings/positives --output_dir processed --tail_sec 2.0
```

If clips come out untrimmed, the background noise is above `--energy_threshold` (default 200): raise it to
1000-3000. If "oi" and "speaker" get split apart, raise `--split_silence_ms` (default 400).

### Kick off training

Copy the old `oi_speaker.onnx` (and `.onnx.data`) aside first if you want to compare against it.

```bash
python training/oi-speaker.py --pos training/training_data/positive_samples --neg training/training_data/negative_samples --output_dir models/openwakeword --model_name oi_speaker --epochs 100
```

### Diagnose

Scores every clip and shows the positive/negative distributions. `--compare` overlays a second model.

```bash
python training/diagnose.py --pos training/training_data/positive_samples --neg training/training_data/negative_samples --compare models/openwakeword/prev/oi_speaker.onnx
```