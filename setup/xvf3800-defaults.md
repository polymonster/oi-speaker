# XVF3800 tuning defaults

What this speaker's reSpeaker XVF3800 reported before any tuning (read 2026-11-29). The array
forgets changes on power off unless `SAVE_CONFIGURATION` is used, so these are also what it comes
back to.

| parameter | default | what it does |
|---|---|---|
| `AUDIO_MGR_SYS_DELAY` | `12` | delay applied to the reference before the canceller, samples at 16 kHz |
| `PP_ECHOONOFF` | `1` | echo suppressor after the canceller (0 off, 1 on) |
| `PP_DTSENSITIVE` | `0` | double talk: low favours echo suppression, high favours the voice. 0..5 or 10..15 |
| `PP_MGSCALE` | `1000.0, 1.0, 1000.0` | echo suppression gain scale: max, min, current (current is min or max) |
| `PP_GAMMA_E` | `1.0` | over-subtraction of direct and early echo, 0..2 |
| `PP_GAMMA_ETAIL` | `1.0` | over-subtraction of the echo tail, 0..2 |
| `PP_NLATTENONOFF` | `1` | non-linear echo attenuation (0 off, 1 on) |

## Put them back

```bash
xvf3800 AUDIO_MGR_SYS_DELAY --values 12
xvf3800 PP_ECHOONOFF --values 1
xvf3800 PP_DTSENSITIVE --values 0
xvf3800 PP_MGSCALE --values 1000 1 1000
xvf3800 PP_GAMMA_E --values 1.0
xvf3800 PP_GAMMA_ETAIL --values 1.0
xvf3800 PP_NLATTENONOFF --values 1
```

Or everything, including anything saved to flash: `xvf3800 CLEAR_CONFIGURATION --values 1`, then
power cycle the array.
