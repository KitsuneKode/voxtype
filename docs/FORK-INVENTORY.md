# What the kitsune fork carries beyond upstream

Inventory of `sync/upstream-dev-2026-11-30`, 2026-11-30: `kitsune/live`
(`f5f2af95`) merged with `upstream/dev` (`2b5eca09`, 1.3.2 final).

## Base

| | |
|---|---|
| Upstream | `peteonrails/voxtype` `dev` = `2b5eca09` (1.3.2 final, tagged 28 Nov) |
| Fork | `kitsune/live` = `f5f2af95`, last merged with upstream at `cc16ad0e` (1.3.2-rc4, merge `50d56944`) |
| Fork-only commits | 94 (`git log --no-merges upstream/dev..kitsune/live`, less `ac7edeed`, which is upstream's own news commit from `main`) |
| Fork diff against `upstream/dev` | 127 files, +26,234 / −1,445 lines |
| Of that | vendored `crates/parakeet-rs` +8,182 (the fork's patch on top of 0.3.5: +426 / −10); `examples/osd-packages/kitsune-hud` +1,345; `src/daemon.rs` +3,302 / −939 |

Upstream added only the 1.3.2 version bump and the website news since the
rc4 merge, so this sync had no conflicts. The duplicates the rc4 merge left
were checked again (section 4).

## 1. Summary

Status values: **upstream already** (upstream ships it; the fork keeps at most
a small difference), **open** (a PR or issue already open upstream),
**upstreamable** (no PR yet; small enough, and in a shape upstream has asked
for or would plausibly take), **shuush** (belongs in Shuush on top of stock
voxtype), **daemon** (must stay inside a capture/recognition daemon; no hook
can do it from outside), **drop**.

| Status | Features | Commits | What |
|---|---|---|---|
| upstream already | 3 | 4 | delivered signal, OSD on the focused monitor, clipboard restore |
| open | 11 | 33 | #925, #1122 + #923, final pass (#1131), #1155, rescoring (#1131 → parakeet-rs), preedit driver (#1131, later), #1130, #1154, #926, #1128, #1129 |
| upstreamable | 12 | 16 | ORT per-shape memory (to parakeet-rs), `pad_secs`, `streaming_max_pause_secs`, profile `terms_file` reload, idle unload + cold load, status backend, paste timing, cancelled-take recovery, `last_take.wav`, wtype/ydotool on stdin, short-tap state, dead-input guard for silent sources (new on this branch) |
| shuush | 9 | 30 | `read_field`, streamed cleanup, post-process cancel/skip, `paste_over_chars`, take queue, privacy and take identity, OSD host, kitsune-hud, patched wtype |
| daemon | 3 | 8 | warm mic and pre-roll, dead-mic reopen, adaptive `release_tail_ms` |
| drop | 4 | 4 | skip-final-pass-when-clean, OSD pixel offsets, ALSA double enumeration, `parakeet_eval` |
| | **42** | **95** | |

The same 94 commits in the classes of Shuush's
`docs/ARCHITECTURE-voxtype-layer.md` (branch `docs/voxtype-layer`, written
against 73 commits at `828874e2`):

| Class | 28 Nov (73) | 21 commits since | Today (94) | Moved by the 29 Nov reply on #1131 |
|---|---|---|---|---|
| (a) already upstream | 4 | 0 | 4 | — |
| (b) upstreamable | 20 | 5 | 25 | — |
| (c) into Shuush | 34 | 11 | 45 | the preedit `commit_string` driver (14 commits) is now wanted upstream later, without `read_field`; only `read_field` and the surrounding-text reader (2) stay Shuush-only |
| (d) stays in a daemon | 11 | 5 | 16 | the final pass (4) has a named upstream shape, engine-agnostic on top of #1122; rescoring (3) goes to parakeet-rs first |
| (e) drop | 4 | 0 | 4 | — |

The 21 new commits: (b) `b69a2a7f` recover outcome, `fc0c7d6a` paste
timing, `8df49694` status backend, `eb8c9ee5` terms reload, `25620e59` stdin;
(c) six preedit (`242549a1` `b4a6805e` `48c896e2` `2fdfa786` `1710222b`
`df72cfa6`) and five take/privacy (`0b29ae58` `f81251cd` `35afd7e6`
`38d5204a` `b78c671e`); (d) `51a512f2` release tail, `fef8823c` and
`471594ae` final pass, `6a809eda` dead-mic reopen, `6716e122` ORT memory.

Other facts in that document that have changed since 28 Nov:

- The maintainer has replied (#1131, 29 Nov) with an order: final pass, then
  padding and pause cap, then the preview file, then preedit. #1128, #1129
  and #1130 are reviewed; #1130 needs one change (a take that processes to
  `"\n"` must not count as empty).
- The notify-send timeout and the ORT thread fix are open, as #1154 and #1155.
- `warm_mic_secs = 3`, `release_tail_ms = 400` and `queue_dictations = true`
  are now set in the owner's `config.toml`.
- The vendored crate's patch is 426 lines, not 403 (`6716e122` added the
  memory-pattern fix).
- #529 and #28 are closed: `retain_audio` was fixed for meetings in 1.3.0,
  and #28 was superseded by streaming. A dictation's last take needs its own
  issue.

## 2. Every feature

Size is lines added/removed by the feature's commits as first written (later
merges moved some of them). "Needed" is for the owner's setup today: Parakeet
`parakeet-unified-en-0.6b` on CUDA, streaming with `streaming_commit = "on_stop"`
and the final pass, Shuush post-processing, kuwai's island hosting the OSD.

### 2.1 Streaming, final pass, Parakeet

| Feature | What it does for the owner | Commits, size | Status | Stock voxtype instead | Needed |
|---|---|---|---|---|---|
| Parakeet streaming defaults and deltas | Streaming starts with valid context lengths; repeated words are not dropped; the tail keeps its space | `d8485461`, +35/−13 | open: #925 (issue #921) | Default context lengths fail to start; deltas can drop repeated words | Yes, while the live stream drives the pill and preedit |
| Deferred commit, preview file | `streaming_commit = "on_stop"`: nothing typed while speaking; the live text goes to `streaming_preview_file` for the pill; one delivery at stop; a drained stop hands the backend the end of the take; `--wait` works | `4c22fe03` `89a61c22` `a58271c6` `89df068e`, +799/−48 | open: #1122 (sjawhar, renamed to `streaming_commit` per #1131), then the preview file as its own PR (#923) | Streaming types as it goes; batch mode types once with no live text | Yes, until #1122 lands; the preview file after it |
| Final pass | At stop the whole take is decoded again offline (WER 2.17% on 73 LibriSpeech clips, offline accuracy); long takes are split at pauses and decoded while recording; a failed pass is retried in pieces of at most 10 s (only the part the background pieces had not reached); pieces default to at most 20 s (`examples/final_pass_segments.rs` compares lengths) | `2d076eda` `54eb3cd4` `fef8823c` `471594ae`, +1,374/−123 | open: #1131, next after #1122, asked to be engine-agnostic: re-decode the audio `[streaming_recovery]` keeps with the active engine's batch path, streamed text as fallback | `[streaming_recovery]` re-decodes the kept audio only when streaming fails; batch mode gives the same accuracy without live text | Yes. The owner's config sets `final_pass_segment_secs = 20` since 2026-12-03 (it was 45; section 5) |
| Skip the final pass when the stream ends cleanly | Opt-in: no final pass when the last chunk ended in silence | `eed94e06`, +201/−4 | drop | — | No: off in the owner's config, and the pass costs well under a second on the GPU |
| ORT per-shape memory | GPU sessions keep no memory plan per input shape, so one out-of-memory final pass no longer breaks every later run until a restart | `6716e122`, +23 (in the vendored crate) | upstreamable, to parakeet-rs (it is a session-builder option there), with `score_pieces` | Every new take length adds a CUDA arena block; after one OOM, later runs fail until restart | Yes, on CUDA. Ends with ONNX Runtime at 2.0 |
| ORT threads block between runs | Worker threads stop spinning between chunks (200 s of CPU over 9 threads for 70 s of GPU dictation) | `83c5cdd6`, +18/−4 | open: #1155 | Threads spin | Yes, in streaming mode |
| End padding (`pad_secs`) | A final-pass piece that ends mid-speech is padded (cut-off clips WER 3.39% → 2.26%) | `18c282cc`, +151/−5 (and part of `7c005fd2`) | upstreamable: invited as a small PR in #1131 | Last word can be clipped when the key is released on it | Less with `release_tail_ms = 400`, still useful |
| Long-pause cap (`streaming_max_pause_secs`) | Pauses longer than the left context are shortened in the live feed, so the stream does not drop the next sentence's first words (stream WER after 5–8 s pauses 10.47% → 5.01%) | `15ed6e61`, +110 (and part of `7c005fd2`) | upstreamable: invited as a small PR in #1131 | The live stream drops words after a long pause | Yes for the live preview; the final pass is unaffected |
| Acoustic vocabulary rescoring | Spans that sound like a term in `vocabulary_file` / `corrections_file` are rescored by the model (names WER 2.17% → 1.83%) | `2f756366` (vendor, +7,771/−2), `f58300d9` +1,202/−13, `7c005fd2` +340/−111 | open: #1131 asks for `score_pieces` in parakeet-rs first, later rescoring on the GGUF path from profile vocabulary; upstream will not take a vendored parakeet-rs | `[text] replacements`, profile `vocabulary.terms` (text level only) | Measure: Shuush's text-level vocabulary covers part of it |
| Profile `terms_file` reloaded at take start | A changed profile `terms_file` (Shuush's `do-vocabulary.json`) is read again when a take starts, and its terms lead the rescoring list | `eb8c9ee5`, +129/−7 | upstreamable: stock loads profile vocabularies once, at daemon start | A changed `terms_file` needs a daemon restart | Yes, for the `do` profile |
| Idle unload, cold-start background load | `idle_unload_secs = 120` frees CUDA VRAM when idle; a cold streaming start loads the model in the background while recording | `cd8e28c5` `703bc182`, +544/−114 | upstreamable: #1131 asks for an issue each, since they overlap `on_demand_loading` | `on_demand_loading` (load per take) or a resident model | Yes |
| Status names the real backend | `voxtype status --extended` says "GPU (CUDA)" or "CPU" from the provider Parakeet actually loaded, not the install | `8df49694`, +194/−4 | upstreamable (issue first) | Describes the install ("GPU (Vulkan)") | Nice to have |

### 2.2 Input method, delivery, post-process

| Feature | What it does for the owner | Commits, size | Status | Stock voxtype instead | Needed |
|---|---|---|---|---|---|
| Preedit (`[output] preedit`) | The words heard so far show as underlined preedit in the focused field (only the tail of a long take); the final text replaces it in one `commit_string`, no synthesized keys; a line break or a field without text-input-v3 falls back to the next driver; joins with a space where one is missing; a take shuush-ime committed reports delivered | 14 commits (`af25be51` … `df72cfa6`, Appendix A), +2,909/−145 | open: #1131 item 3, later in the cycle, as an opt-in driver behind the `preedit` feature; the input method must be released when the take ends (today it lingers 120 s, `preedit::LINGER`) | wtype / paste | Yes |
| `read_field`, surrounding text | The input method also binds to read the focused field around the cursor into `field_text.json`, during and after a take (Shuush's edit learning and spacing) | `8e5b1661` `aefb6974`, +406/−98 | shuush (`shuush-ime`): the maintainer declined it in #1131 on privacy grounds | Nothing; AT-SPI from Shuush | Yes, for Shuush learning |
| Streamed cleanup typing | The post-process command's output is typed sentence by sentence as it arrives; history recorded like the batch path | `3eb2e087` `b7a29705`, +1,267/−219 | shuush (delivery queue) | Cleanup runs whole, typed once | Less with preedit, still used (`[output.post_process] streaming = true`) |
| Post-process cancel, skip, master switch | Cancel the running cleanup, or skip it and type the raw text | `55db9077`, +436/−72 | shuush (issue #924 open, no reply) | Wait for `timeout_ms` | Yes |
| Filler-only take | A take of only filler words ends quietly | `9614b147`, +10 | open: #1130, reviewed, one change asked | "Polishing" flash | Minor |
| Profiles honour `trim` | `[profiles.*]` keeps `[output.post_process] trim` | part of `f67d1422`, +115/−17 (the rest is preedit privacy) | open: #1129, reviewed | Profiles force `trim = true` | Yes, while Shuush uses `[profiles.*]` |
| `paste_over_chars` | A final text longer than 300 characters is pasted instead of typed, also with streamed cleanup | `74810da1` `bb8aebb4`, +100/−8 | shuush | `record stop --paste`, or `mode = "paste"` | Yes |
| Paste keystroke timing | The paste key follows `wl-copy` at once; the wait (at least 100 ms) moves to before the clipboard restore | `fc0c7d6a`, +60/−39 | upstreamable | Sleeps `pre_type_delay_ms` before the keystroke | Saves up to 100 ms a paste |
| Take queue (`queue_dictations`) | A start while the previous take is still transcribing or typing is queued (at most 3) and delivered in take order; queued cancels and overrides apply to the right take; a dead input task exits the daemon so systemd restarts it | 7 commits (`5ef3fdd1` … `27802e85`), +2,371/−751 | shuush (its delivery queue makes the daemon busy only while recognising) | A start sent while output runs is ignored (#1004 guard) | Yes, `queue_dictations = true` |
| Privacy and take identity | Each take has an id; delivery and previews are guarded per take; a take Shuush marks private never reaches the clipboard, a notice or kept audio; a sensitive field hides the preview; a take whose window lost focus is held for recovery; a cancelled or failed take keeps no audio unless its field is known not to be private; pre_type_delay reaches wtype as `-s` | `4806c1e1` `0b29ae58` `f81251cd` `35afd7e6` `38d5204a` `b78c671e`, +1,343/−218 | shuush for the policy; the daemon half (no kept audio, no clipboard) is needed only while the fork keeps audio | `[history] exclude_apps`, `keep_failed_recordings = false` | Yes |
| wtype and ydotool on stdin, content-logging gate | Dictated words reach wtype and ydotool on stdin, not argv (readable by any process in `/proc`), and stay out of debug logs unless `VOXTYPE_LOG_CONTENT=1` | `25620e59`, +157/−47 | upstreamable: a privacy fix; stock passes the text after `--` on argv | Text on argv | Yes |
| Patched wtype | `scripts/build-wtype.sh`: a wtype with a key gap, for fast and correct typing | `efb95cd5`, +163 | shuush (`shuush build-wtype`), and the patch to wtype itself | Stock wtype | Less with preedit and long pastes |

### 2.3 Audio capture

| Feature | What it does for the owner | Commits, size | Status | Stock voxtype instead | Needed |
|---|---|---|---|---|---|
| Warm microphone and pre-roll | The microphone stays open `warm_mic_secs` after a take and the next take starts with up to `pre_roll_ms` of audio from before the key; caps; whisper-cli keeps its WAV path; shutdown closes the mic; pre-roll never reaches saved audio | `42748d86` `9f9aa09d` `5c6be799` `c7621700` `c198e150` `828874e2`, +1,008/−216 | daemon. Upstream: an issue first, tied to #651 and #1120 | The first syllable can be lost while the device opens | Yes, `warm_mic_secs = 3` |
| Dead-input guard for sources that send nothing (this branch) | `[audio.dead_input]` also stops a take whose source sends no buffers at all, or whose inputs have nothing linked to them (PipeWire graph, checked 1 s and 2 s into the take), and the alert names the source actually recorded from (`PIPEWIRE_NODE` / `PULSE_SOURCE`, not the default) | one commit on `sync/upstream-dev-2026-11-30` (`src/audio/input_guard.rs`, `levels.rs`) | upstreamable: a fix to upstream's own guard (#1131 asks for an issue per feature; this is a bug report: the 30 Nov `easyeffects_source` outage, silent takes for hours, no alert) | The guard counts its window in samples, so a source sending no buffers is never judged; it names `pactl get-default-source`, which is not the recorded source when the ALSA plugin is pointed elsewhere | Yes |
| Dead-mic reopen | A take whose (resumed warm) stream gives exact digital zeros for 300 ms is reopened once, and the user is told | `6a809eda`, +261/−33 | daemon, with the warm mic. Upstreamable as a step before `[audio.dead_input]` gives up | `[audio.dead_input]` stops the take after 5 s of zeros | Yes, with the warm mic |
| Adaptive `release_tail_ms` | A stop on running speech keeps recording until 150 ms of silence or the cap (400 ms in the owner's config); a silent take stops after 70 ms | `51a512f2`, +802/−3 | daemon (needs the capture path). Upstream: issue first | Stops at the key release; Shuush's toggle can only delay the stop by a fixed time | Yes |
| Media duck and restore | Ducked media comes back at full volume when the player re-creates its stream, and at once at exit | `77040025` `9be6b224`, +328/−25 | open: #1128, reviewed (#1126 overlaps) | Media can stay ducked | Yes, `duck_media = true` |
| ALSA double enumeration | `find_audio_device` enumerates once | `c60ae5c6`, +36/−50 | drop (#1127 overlaps) | Enumerates twice | No |

### 2.4 Recovery, state, notifications

| Feature | What it does for the owner | Commits, size | Status | Stock voxtype instead | Needed |
|---|---|---|---|---|---|
| Cancelled-take recovery | A cancelled take worth keeping (2 s, 1 s of speech) is held 10 minutes; `voxtype record recover` delivers it and publishes its outcome | `3b53a49f` `dd9ec32b` `61876f5d` `b69a2a7f`, +399/−23 | upstreamable: issue first | Nothing for a cancel; `keep_failed_recordings` only for a failed transcription | Yes |
| `last_take.wav` | The last take is kept as 16 kHz mono in the runtime directory, to replay a bad cleanup | `be8c6494`, +101/−11 | upstreamable: its own issue (#529 and #28 are closed) | Failed recordings only | Yes, for Shuush replay and WPM |
| notify-send timeout | notify-send gets 3 s and is killed after, so a wedged server cannot freeze dictation (155 s on 27 Nov) | `5c9a70e6`, +34/−4 | open: #1154 | No deadline on notify-send | Yes |
| OSD outlives a killed daemon | OSD frontends exit with the daemon | `0a52e9a5`, +31 | open: #926 (issue #922) | Pills stack up after a crash | Yes |
| Short-tap state | A tap too short to transcribe goes straight back to idle in the state file | `0ff24f78`, +88/−11 | upstreamable: check against 1.3.2's `too_short` outcome first | A brief "transcribing" | Minor |

### 2.5 OSD

| Feature | What it does for the owner | Commits, size | Status | Stock voxtype instead | Needed |
|---|---|---|---|---|---|
| Delivered signal, linger | Custom styles can linger past idle (`lingering`) to play their exit | `a3cc50ae`, +36/−2 | upstream already: `outcome.json` replaced `output_done`; the fork keeps the 6-line `lingering` for kitsune-hud | The outcome flash | Only for kitsune-hud's exit |
| OSD on the focused monitor | The OSD opens on the monitor being dictated into | `31f69d8b` `d28230cc`, +40/−11 | upstream already: `quickshell/shell.qml` tracks the focused output. This sync removes the fork's leftover `import Quickshell.Hyprland` from `OsdSurface.qml` (section 4) | Same | Upstream's |
| Clipboard restore | Restores the clipboard only while it still holds the dictation | `34d9610b`, +52/−16 | upstream already (`clipboard_restore.rs`, #1003/#1079). The fork keeps its type order in `preferred_mime` (section 4); upstreamable as a small fix | Same, but a copied picture comes back as its link or markup | Upstream's, with the fork's order |
| OSD pixel offsets | `[osd] offset_x`, `offset_y` | `1ec2c1ef`, +125/−1 | drop: both are 0 in the owner's config (stock ignores unknown keys) | `position`, `margin_px`, `top_margin` | No |
| `VOXTYPE_OSD_HOST` | kuwai's island draws the OSD; the launcher waits while the host lives, and stops its own OSD once the host is back | `9446e6c8`, +48; two-pill fix +130 | shuush / kuwai: `[osd] enabled = false` and the island reads stock files | voxtype's own Quickshell OSD | Yes, until kuwai reads stock files |
| kitsune-hud | The owner's pill style package | 8 commits (`5e423725` … `a81ece1c`), +1,490/−145 | shuush (`osd/kitsune-hud/` already there); delete the fork's copy | Stock styles; style packages are welcome upstream (#1149) | In Shuush |
| `parakeet_eval` | Example comparing `[parakeet]` options on WAV files | `f158d10e`, +66 | drop (keep on a research branch) | — | No |

## 3. What the maintainer's plan (#1131, 29 Nov) means for each

1. **Deferred commit**: #1122 lands with the fork's key name,
   `[output] streaming_commit = "live" | "on_stop"`. The fork's `4c22fe03`
   family then shrinks to the preview file and whatever #1122 lacks; check
   the drained stop (`a58271c6`) and the warning (`89df068e`) in its review.
2. **Final pass**: next, as its own PR on #1122, engine-agnostic: re-decode
   the audio streaming recovery keeps, with the active engine's batch path,
   streamed text as the fallback. Not built on parakeet-rs internals: Parakeet
   is moving to GGUF (batch-only today) and ONNX Runtime leaves at 2.0. The
   fork's split at pauses, background decode and piece retry are the parts to
   re-check against `dev`'s long-audio windowing (`max_window_secs`).
3. **`pad_secs`, `streaming_max_pause_secs`**: small separate PRs, after the
   final pass.
4. **Preview file for the OSD** (#923): third.
5. **Preedit**: fourth, opt-in driver behind `preedit`, release the input
   method when the take ends (no 120 s linger), and no `field_text.json` or
   `read_field`. Those two stay Shuush's (`shuush-ime`).
6. **Rescoring**: `score_pieces` to parakeet-rs first; longer term on the GGUF
   path, fed from profile `vocabulary.terms` / `terms_file`, not a second
   Parakeet-only file. The fork's `eb8c9ee5` already feeds profile terms in.
7. **`idle_unload_secs` and the cold-start load**: an issue each.
8. **Everything else** (queue, pre-roll, release tail, recovery, …): an issue
   per feature before code.

## 4. This sync: where the fork's version was kept over upstream's

The merge itself was clean. The duplicates and fork-over-upstream choices
in the tree are these; the rc4 merge commit `50d56944` explains the
streaming-stop and recovery ones in full.

| Where | Kept | Why |
|---|---|---|
| `quickshell/OsdSurface.qml` | **Upstream** (this sync) | The fork's `import Quickshell.Hyprland` was left from `d28230cc` and nothing uses it. Upstream's `shell.qml` tracks the focused monitor through `createQmlObject` because a plain import of a module the Quickshell build lacks fails the whole file; the leftover import would have broken the OSD there. Removed |
| `src/output/clipboard_restore.rs` `preferred_mime` | Fork's type order on upstream's restore | Upstream keeps a text type first, so a copied image (which offers `text/html` beside `image/png`) comes back as its markup after a paste. The fork keeps the picture, then a file list, then text. A real bug for anyone who pastes while an image is on the clipboard |
| `src/output/paste.rs` | Fork: no `pre_type_delay_ms` sleep before the paste key; at least 100 ms before the restore | `wl-copy` returns once it owns the selection; the app reads it when it handles the keystroke, so the wait that matters is before the restore |
| `src/output/wtype.rs`, `ydotool.rs` | Fork: text on stdin | Upstream puts the text on argv, where any process can read it |
| `src/logging.rs`, and the log notes in `docs/CONFIGURATION.md`, `USER_MANUAL.md`, `TROUBLESHOOTING.md` | Fork: debug logging shows lengths; the words need `VOXTYPE_LOG_CONTENT=1` too (this sync updates the docs and three upstream tests) | `25620e59` gated upstream's `Transcribed: {:?}` debug line but left the docs saying debug shows the words, so upstream's `log_privacy`, `history_privacy` and `dictated_text_stays_out_of_the_log_at_the_default_level` failed on `kitsune/live` before this sync. With the gate, `-v` for a timing problem records no dictation |
| `src/failed_recording.rs` | Upstream's, with the fork's privacy check | A cancelled or failed take keeps no audio unless its field is known not to be private |
| `src/daemon.rs` late-start guard (#1004) | Upstream's, only with `queue_dictations` off | A queued start is meant to be taken |
| `src/daemon.rs` `end_streaming` | Hand-merged in `50d56944` | Upstream's recovery runs only when no final pass is pending; the final pass decides an on_stop take's text |
| `src/audio/input_guard.rs`, `levels.rs` | Upstream's guard, extended (this branch) | A real bug: the window counts down per sample and the pump wakes only on a chunk, so a source with no buffers (30 Nov, `easyeffects_source` unlinked for hours) never got a verdict, and the alert named the default source instead of the one recorded from. Now a wall-clock deadline, a PipeWire link check, and the recorded source's name |
| `src/audio/cpal_capture.rs` | Both: the fork's 300 ms dead-mic reopen, then upstream's `[audio.dead_input]` | Not a duplicate: the fork reopens a resumed warm stream that went silent; upstream stops a truly dead device after 5 s |
| `[streaming_recovery]` vs the final-pass retry | Both | Upstream re-decodes the whole take with the batch engine (the same allocation that failed); the fork retries in 10 s pieces first |
| Vendored `crates/parakeet-rs` | Not reformatted | Kept byte-for-byte as vendored plus the patch, so a later swap to a git dependency diffs cleanly; `cargo fmt --check` reports only that crate |

Fork-only formatting (`rustfmt` on 8 fork-added files) is in its own commit.

## 5. Upstream features since 1.3.1 the owner's config does not name

Read from `~/.config/voxtype/config.toml`, not changed.

| Upstream feature | In the owner's config | Recommendation |
|---|---|---|
| `[audio.dead_input]` (1.3.2): stop a take whose device gives only digital zeros for 5 s, error cue, notice naming the source | Not named; **on by default** | Leave on. Runs after the fork's 300 ms reopen, so a warm-mic stall is reopened first and a truly dead device still stops. Name it explicitly if a different window is wanted |
| `[streaming_recovery]` (1.3.2): keep the capture while streaming; on a backend error or a stop over `stop_timeout_secs` (30) re-decode with the batch engine | Not named; **on by default** | Leave on. With `on_stop` and the final pass it acts only when no final pass is pending |
| Hyprland paste driver (1.3.2): `driver_order = ["hyprland", …]`, paste key through `hyprctl` with the real keymap | Not used | Worth trying for paste (`profiles.agent` and every take over `paste_over_chars = 300`): wtype's keymap puts its first key on keycode 1, which XWayland/Electron apps read as Escape. Test it against the `voxtype_suppress` submap `pre_output_command` enters. Paste-only; `mode = "type"` skips it |
| Bounded clipboard restore (1.3.2): `restore_clipboard = true`, newer copy wins, off the event loop | `restore_clipboard` not set (off) | Turn on if long pastes should not leave the dictation on the clipboard; the fork's picture-first order applies |
| `keep_failed_recordings` (1.3.x): failed transcriptions keep their audio in `~/.local/state/voxtype/failed-audio/` | Default (on) | Leave on; the fork drops a private take's audio |
| Parakeet GGUF through transcribe.cpp (`parakeet-tdt-0.6b-v3-*.gguf`, `gguf_backend`) | ONNX `parakeet-unified-en-0.6b-fp16` | Where upstream's Parakeet is going (ONNX Runtime leaves at 2.0). Batch-only, so no live preview yet; benchmark it against the fork's final pass before 2.0 |
| (fork key) `final_pass_segment_secs` | **`20`** (was 45 until 2026-12-03) | Done. Measured with `examples/final_pass_segments.rs` on 735 s of public and synthetic speech: 20 s has the shortest p90 wait after release on the GPU (255 ms; 45 s: 412 ms) and half the longest tail (21 s vs 46 s), with no words lost at the cuts beyond noise; 15 s was close (best median, worse p90) |

Not relevant here: Omarchy/OpenAI cleanup backends (Shuush cleans), Whisper
state reuse and loop retry (Parakeet), `--language` routing (English),
xdotool (Wayland).

## Appendix A: every fork commit

Oldest first.

| Commit | Feature | Status |
|---|---|---|
| `d8485461` | Parakeet streaming defaults and deltas | open #925 |
| `4c22fe03` | Deferred commit, preview file, `--wait` | open #1122 / #923 |
| `0a52e9a5` | OSD outlives a killed daemon | open #926 |
| `89a61c22` | Preview stays up until delivery | open #923 |
| `a3cc50ae` | Delivered signal, linger | upstream already |
| `a58271c6` | Drained stop hands the backend the tail | open #1122 |
| `31f69d8b` | OSD on the focused monitor | upstream already |
| `55db9077` | Post-process cancel, skip, switch | shuush |
| `d28230cc` | OSD follows Hyprland's focused monitor | upstream already |
| `1ec2c1ef` | OSD pixel offsets | drop |
| `5e423725` | kitsune-hud | shuush |
| `2d076eda` | Final pass | open #1131 |
| `5c134b94` | kitsune-hud | shuush |
| `bc88956a` | kitsune-hud | shuush |
| `82ee1f59` | kitsune-hud | shuush |
| `91819d7b` | kitsune-hud | shuush |
| `fe604e69` | kitsune-hud | shuush |
| `52d95e76` | kitsune-hud | shuush |
| `9446e6c8` | `VOXTYPE_OSD_HOST` | shuush |
| `54eb3cd4` | Final pass split at pauses, decoded while recording | open #1131 |
| `efb95cd5` | Patched wtype | shuush |
| `3eb2e087` | Streamed cleanup typing | shuush |
| `be8c6494` | `last_take.wav` | upstreamable |
| `a81ece1c` | kitsune-hud | shuush |
| `83c5cdd6` | ORT threads block | open #1155 |
| `cd8e28c5` | `idle_unload_secs` | upstreamable |
| `703bc182` | Cold-start background load | upstreamable |
| `c60ae5c6` | ALSA double enumeration | drop |
| `f158d10e` | `parakeet_eval` | drop |
| `2f756366` | Vendor parakeet-rs 0.3.5 | open #1131 (parakeet-rs) |
| `18c282cc` | `pad_secs` | upstreamable |
| `eed94e06` | Skip the final pass when clean | drop |
| `15ed6e61` | `streaming_max_pause_secs` | upstreamable |
| `f58300d9` | Vocabulary rescoring | open #1131 (parakeet-rs) |
| `7c005fd2` | Review fixes: padding, pause cap, rescoring | open #1131 (parakeet-rs) |
| `77040025` | Media restore, re-created streams | open #1128 |
| `af25be51` | Preedit | open #1131 (later) |
| `9614b147` | Filler-only take | open #1130 |
| `a8a4189e` | Preedit | open #1131 (later) |
| `661bf49d` | Preedit | open #1131 (later) |
| `8e5b1661` | Surrounding text after a take | shuush |
| `f67d1422` | Review findings; profiles honour `trim` | open #1129 |
| `80827be8` | Preedit | open #1131 (later) |
| `b7a29705` | Streamed cleanup history | shuush |
| `89df068e` | No post_process warning with on_stop | open #1122 |
| `ba48c455` | Preedit | open #1131 (later) |
| `4806c1e1` | Private take leaves no trace | shuush |
| `cf5291c2` | Preedit | open #1131 (later) |
| `aefb6974` | `read_field` | shuush |
| `895e7ae7` | Preedit | open #1131 (later) |
| `74810da1` | `paste_over_chars` | shuush |
| `bb8aebb4` | Long take pasted with streamed cleanup | shuush |
| `3b53a49f` | Cancelled-take recovery | upstreamable |
| `c330c0e4` | Preedit `live_in_field` | open #1131 (later) |
| `dd9ec32b` | Cancelled-take recovery | upstreamable |
| `34d9610b` | Clipboard restore | upstream already |
| `42748d86` | Warm mic, pre-roll | daemon |
| `5ef3fdd1` | Take queue | shuush |
| `5c9a70e6` | notify-send timeout | open #1154 |
| `9f9aa09d` | Warm mic, pre-roll | daemon |
| `5c6be799` | Warm mic, pre-roll | daemon |
| `e5429c6d` | Take queue | shuush |
| `30848d93` | Take queue | shuush |
| `0603abfb` | Take queue | shuush |
| `156dc261` | Take queue | shuush |
| `1b00c3b0` | Take queue | shuush |
| `27802e85` | Take queue | shuush |
| `61876f5d` | Cancelled-take recovery | upstreamable |
| `c7621700` | Warm mic, pre-roll | daemon |
| `9be6b224` | Media restore at exit | open #1128 |
| `c198e150` | Warm mic, pre-roll | daemon |
| `0ff24f78` | Short-tap state | upstreamable |
| `828874e2` | Warm mic, pre-roll | daemon |
| `51a512f2` | Adaptive `release_tail_ms` | daemon |
| `242549a1` | Preedit | open #1131 (later) |
| `b4a6805e` | Preedit | open #1131 (later) |
| `48c896e2` | Preedit | open #1131 (later) |
| `0b29ae58` | Take identity | shuush |
| `f81251cd` | Privacy | shuush |
| `2fdfa786` | Preedit | open #1131 (later) |
| `35afd7e6` | Take identity | shuush |
| `fef8823c` | Final-pass retry in pieces | open #1131 |
| `1710222b` | Preedit | open #1131 (later) |
| `6a809eda` | Dead-mic reopen | daemon |
| `b69a2a7f` | Cancelled-take recovery | upstreamable |
| `df72cfa6` | Preedit | open #1131 (later) |
| `b78c671e` | Take identity | shuush |
| `fc0c7d6a` | Paste timing | upstreamable |
| `8df49694` | Status backend | upstreamable |
| `6716e122` | ORT per-shape memory | upstreamable |
| `471594ae` | Final pass 20 s pieces | open #1131 |
| `eb8c9ee5` | Profile `terms_file` reload | upstreamable |
| `25620e59` | wtype/ydotool on stdin | upstreamable |
| `38d5204a` | Privacy | shuush |

## Appendix B: how this was checked

- Commits: `git log --no-merges upstream/dev..kitsune/live`; sizes from
  `git show --numstat` per commit; totals from `git diff --shortstat
  upstream/dev`.
- Upstream since 1.3.1: `git log v1.3.1..upstream/dev`, `config/default.toml`
  and `docs/CONFIGURATION.md` on `upstream/dev`.
- Duplicates: the rc4 merge message (`50d56944`), then reading
  `quickshell/shell.qml`, `OsdSurface.qml`, `clipboard_restore.rs`,
  `paste.rs`, `wtype.rs`, `cpal_capture.rs`, `notification.rs` and
  `daemon.rs` against `upstream/dev`.
- Upstream state: `gh issue view 1131 --comments`, `gh pr view` for #925,
  #926, #1122, #1126, #1127, #1128, #1129, #1130, #1149, #1154, #1155;
  `gh issue view` for #28, #529, #651, #921–#924, #1120.
