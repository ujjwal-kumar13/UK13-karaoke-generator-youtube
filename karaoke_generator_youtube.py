#!/usr/bin/env python3
"""
Karaoke Video Generator v15
============================
Builds on v14. Fixes a real bug found on the very first live test of
v14's Bug 2 fix (see v14's own docstring below for that fix's design):
when the user tried a real lyrics-file run on "Hotel California," the
console showed `Forced alignment failed (2 word(s) failed the vocab
pre-flight check...); falling back to Whisper-based timing.` -- meaning
real forced alignment never ran at all, and the whole song fell back to
a much cruder proportional-block timing method (`allocate_lines_to_
blocks()`), which is what actually caused what the user reported next:
"the karaoke video rendering is just speeding forward and is off by
atleast 15 seconds within a minute" -- a growing drift consistent with
that fallback's coarser, non-word-level timing approximation, not the
v14 windowing fix (which never got a chance to run this time).

Root cause (read directly from the user's own console output): the vocab
pre-flight check flagged two words in their real lyrics file, both with
`romanized='' bad_chars=['']` -- i.e. a totally empty romanized form:
`word='1969"'` (a numeral with a trailing straight double-quote) and
`word='"'` (a standalone double-quote used as its own "word", from a
stray space before a closing quote, e.g. `"Relax, " said...`). A
quotation mark carries no sung sound at all -- there's nothing to
romanize it INTO -- so it's safe to strip from the text fed to the
aligner without changing what's actually sung or (since the on-screen
captions are built from the aligner's own per-word output, not this raw
text) what's displayed.

Changes in this version:
  - New `_strip_alignment_noise_chars()`: removes straight and curly
    double quotes (only -- apostrophes/single quotes are deliberately
    left alone, since the same real lyrics file had several contractions
    using a straight apostrophe, e.g. "haven't", and none of those were
    flagged as vocab problems).
  - `forced_align_lyrics()` now builds a quote-stripped copy of the
    lyrics text used ONLY for the vocab check and the actual alignment
    call. The original, unstripped text is still used for every line's
    displayed `"text"` field (console/diagnostics) and its ad-lib-parens
    check -- unaffected. Per-line word counts are computed from the SAME
    cleaned text used for alignment (not the original), so a line where
    stripping removed an entire orphaned quote "word" doesn't desync
    downstream line-to-word slicing.
  - The vocab pre-flight's error message now also suggests spelling out
    a numeral in words (e.g. "1969" -> "nineteen sixty-nine") if a
    problem remains after this fix -- honest hedge: whether a bare
    numeral (no quote attached) romanizes successfully at all could not
    be verified in this sandbox (the real aligner/tokenizer can't load
    here, same previously-disclosed network limitation), so this failure
    mode may or may not be fully resolved by quote-stripping alone for
    every lyrics file.

Verified in this sandbox (network-blocked from the real aligner, so
verified via faithful mocks built directly from the exact reported
failure signature): confirmed the quote-stripping helper handles both
reported cases correctly while leaving apostrophes/contractions
untouched; confirmed, via a mocked vocab-check reproducing the exact
`bad_chars=['']` signature, that the standalone-quote-as-a-word case is
fully resolved after stripping, and that quote characters ARE
successfully removed from the digit-adjacent case either way (whether
the bare numeral then passes depends on the real aligner, unverified
here); confirmed end-to-end through `forced_align_lyrics()` (with the ML
calls mocked) that word counts correctly follow the stripped text even
when a line's word count shrinks after cleaning, and that the original,
quote-containing text is still what's preserved for display. `py_compile`
clean; confirmed via `grep -n "input("` no new prompts were added.

---- v14 docstring (unchanged, kept for history) ----

Karaoke Video Generator v14
============================
Builds on v13. Addresses Bug 2 of 2 found on "Hotel California": the
forced-alignment path (lyrics-file provided) showed timing drift that was
NOT a constant offset -- +8.6s at the first line, near-zero through the
middle of the song, growing again to +6-8s near the ad-lib-heavy ending.
That pattern pointed at local forced-alignment drift caused by giving the
aligner audio stretches it has no matching lyrics text for: a long pure-
instrumental intro (~52s on this song) before any lyrics start, and an
ad-libbed outro ("Okay" etc.) the lyrics file doesn't transcribe.

Fix: before running forced alignment, run a fast, coarse pass over the
RAW (pre-separation) audio -- using Whisper's small/fast "base" model, not
the full "medium" model used for real transcription -- purely to detect
where vocal activity starts and ends (reusing v13's already-fixed
low-confidence-segment filtering, so a loud-instrumental hallucination
doesn't get mistaken for the vocal start). That gives a padded
[onset, offset] window. If the window meaningfully trims the track (at
least 3s off either end), the forced-aligner's input audio is trimmed to
just that window before alignment runs, removing the ambiguous stretches
entirely -- then the window's start time is added back onto every
resulting word timestamp so results still line up with the original,
untrimmed track. If detection finds nothing, or the window barely trims
anything, or the trim itself fails for any reason, this falls back
automatically to today's original full-audio alignment -- it cannot make
alignment worse or break it outright.

New/changed:
  - `run_whisper()` gained an optional `model_size` parameter (defaults to
    `Config.WHISPER_MODEL_SIZE` as before) so this new step can request
    the fast "base" model without touching the pipeline's real
    transcription calls.
  - New `detect_vocal_window(raw_audio_path, pad_before=2.0, pad_after=2.0)`.
  - `forced_align_lyrics()` gained an optional `vocal_window=None`
    parameter implementing the trim-then-offset-back logic described
    above.
  - `main()` now calls `detect_vocal_window(audio_path)` (the raw,
    pre-separation audio, already in scope) immediately before the
    existing `forced_align_lyrics(...)` call, and passes the result
    through.

Scope, per explicit instruction: this change is confined entirely to the
forced-alignment / lyrics-file code path. `forced_align_lyrics()` is only
ever called when a lyrics file was provided, so the no-lyrics-file
YouTube flow (Whisper-only path) is completely unaffected by this change,
and no new user prompts were added anywhere in this file (verified via
`grep -n "input("`).

IMPORTANT finding during testing, and how it changed this design:
`detect_vocal_window()`'s coarse Whisper pass was initially built exactly
like a normal `run_whisper()` call. Testing it directly against a real
slice of "Hotel California" (silence/instrumental intro, then vocals)
uncovered two real problems, both fixed before this shipped:

  1. Non-determinism: two back-to-back runs on the byte-identical audio
     file produced completely different segments (one run's first
     surviving segment started at ~4.8s, another's at ~17s) -- traced to
     Whisper's own default temperature-fallback (randomly-sampled retries
     when its confidence checks fail), which is fine for real
     transcription but unacceptable for a boundary-detection step that
     must give the same answer every time. Fixed by adding an optional
     `temperature` parameter to `run_whisper()` (default `None` --
     identical behavior for every other caller) and having
     `detect_vocal_window()` pass `temperature=0.0` for single-pass,
     deterministic decoding. Confirmed deterministic across repeated runs
     after this change.
  2. Confident false positives during instrumental: even once
     deterministic, Whisper reliably captioned purely-instrumental
     stretches with filler text like " Music" -- confidently (these pass
     the existing avg_logprob/no_speech_prob hallucination filter
     unchanged, since Whisper "genuinely" heard them as music captions,
     not garbled speech). Using the first such segment as the detected
     vocal onset would have been badly wrong. Fixed with a new
     `_is_nonlyric_filler_text()` check, applied only inside
     `detect_vocal_window()` before blocks are computed -- filters out
     segments that are empty, or reduce to "music"/"instrumental" once
     punctuation and symbols are stripped -- WITHOUT touching
     `clean_whisper_segments()`/`segments_as_blocks()` themselves, so
     nothing about real transcription elsewhere in the pipeline changed.

After both fixes: on a real 80s slice of the user's own "Hotel California"
file (~52s silent/instrumental lead-in, matching this song's known
structure), `detect_vocal_window()` deterministically detected onset
~49.7s (padded 2s before a true detected vocal start of ~51.7s) across
repeated runs -- closely matching the ~52s ground truth independently
established during the v13 diagnosis (both the original correct run's own
51.94s, and this session's own direct-transcription cross-check).

The trim-and-offset-back logic inside `forced_align_lyrics()` was verified
with the real ffmpeg trim command run against a real wav file, and
`ctc_forced_aligner`'s ML-facing calls mocked out (that model still can't
load in this sandbox -- consistent with previously-disclosed sandbox
limits on downloading ML model weights): confirmed the aligner's input
audio is correctly swapped to the trimmed file only when the window
meaningfully trims (>=3s off either end), falls back to the original
untrimmed file otherwise (including when `vocal_window=None`, preserving
v13's exact behavior for any caller that doesn't pass it), and that every
resulting word timestamp has the window's onset correctly added back on.
What could NOT be verified here is the real aligner's own behavior on the
trimmed audio -- that needs the user's next real lyrics-file run to
confirm.

---- v13 docstring (unchanged, kept for history) ----

Karaoke Video Generator v13
============================
Builds on v12. Fixes a real false-positive bug found on a "Hotel
California" re-run: the low-confidence Whisper-segment filter
(`clean_whisper_segments()`, no-lyrics-file path) discarded the song's
real, correctly-sung opening line ("On a dark desert highway, cool wind
in my hair,") as "likely instrumental hallucination" -- confirmed by the
user's own console output ("Filtered out 1 low-confidence segment(s)"),
and independently confirmed by directly transcribing the user's uploaded
video's audio: the true vocal onset is ~52s, matching this pipeline's own
earlier correct run on the same song, while the run that dropped this
segment showed its first surviving line starting ~8s later with
truncated text ("of colitas rising up through the air" -- missing the
real opening words).

Root cause: the filter's only signal was `avg_logprob` (the model's
confidence in the exact words it transcribed), which can legitimately be
low for a real, quietly-sung vocal entrance right after a long
instrumental passage -- confirmed with a real example from this exact
song: Whisper transcribed the correct text for this line, yet its own
`no_speech_prob` (a separate, more direct "is there even speech here"
estimate) for that segment was 0.65, meaning Whisper itself was not
confident there was speech there despite getting the words right. A
single avg_logprob threshold can't tell "acoustically uncertain but real"
apart from "genuinely nothing there."

Changes in this version:

  1. New `Config.MAX_NO_SPEECH_PROB_FOR_DROP` (0.85). A segment is now
     only dropped as likely hallucination when BOTH `avg_logprob <
     Config.MIN_AVG_LOGPROB` AND `no_speech_prob >=
     Config.MAX_NO_SPEECH_PROB_FOR_DROP` -- requiring agreement between
     two different, more independent signals, rather than trusting
     avg_logprob alone.
  2. New shared `_is_likely_hallucination(seg)` helper used by both
     `clean_whisper_segments()` (the actual filter) and
     `segments_as_blocks()` (for reporting), so the two can never drift
     out of sync with each other.
  3. Transparency improvement: `segments_as_blocks()` now prints each
     dropped segment's timestamp, both scores, and its actual
     transcribed text -- not just a bare count -- so a case like this one
     is immediately diagnosable from the console output next time,
     without needing to reverse-engineer it from a truncated first line
     downstream.
  4. Ticker text updated per the user's own edit: now leads with "LIKE,
     SUBSCRIBE, " before "MAKE REQUESTS FOR YOUR FAVORITE KARAOKE SONG ON
     THE CHANNEL".

This is the more contained of the two bugs found on this song -- the
separate forced-alignment timing drift (v7-lyrics-file path) is not
addressed here; see the pipeline notes for that diagnosis. Recommended
next step once this is confirmed working: try a fresh no-lyrics-file run
on this song again, since it may now get both correct timing AND correct
wording back, the way the original run did.

---- v12 docstring (unchanged, kept for history) ----

Karaoke Video Generator v12
============================
Builds on v11. Two user-requested changes, both confirmed against a real
run (the "Hotel California" test that surfaced v11's word-clipping bug):

  1. Long-line splitting. The user's screenshot showed lines running
     together and losing letters ("shimmering" -> "himmering", "the" ->
     "th"). Root-caused (measured directly against the actual font/panel
     size, not estimated): when no lyrics file is given, each Whisper
     *segment* becomes one on-screen line with no length limit, and
     draw_line() draws that whole line as one un-wrapped string in a
     fixed-size panel image -- anything wider than the panel is silently
     clipped by PIL, both edges, no error. New split_long_lines() breaks
     any line wider than Config.PANEL_W * Config.MAX_LINE_WIDTH_FRACTION
     into two or more shorter lines, splitting at a comma/period/etc.
     nearest the middle when one exists, else at the word-count midpoint,
     recursing so multi-sentence lines fully fit after possibly more than
     one split. Runs right after lines are built, before every other
     per-line step (word-duration capping, slow-line flagging, voice
     classification/overrides, the timing-preview file) so all of those
     already see the final, post-split lines that actually get rendered.
     Applies to every line-building path (lyrics-file forced-alignment,
     Whisper fallback, Whisper-only), not just the Whisper-only case that
     surfaced it, since the same silent-clipping risk exists wherever a
     line ends up too wide, e.g. a long hand-written lyrics-file line.
  2. Per-song output filenames. Every run previously wrote the same two
     hardcoded names (`karaoke_final.mp4`, `thumbnail.png`) into the same
     `karaoke_output` folder, so building a song library meant each new
     song silently overwrote the previous song's finished video and
     thumbnail. New `sanitize_filename_component()` strips filesystem-
     unsafe characters from the song title; `render_video()` and
     `generate_thumbnail()` both gained an `output_filename` parameter
     (with the old hardcoded names kept as defaults, for any other
     caller); `main()` now names the two deliverables `<Song Title>
     Karaoke.mp4` / `<Song Title> Thumbnail.png`. Scope note: only these
     two kept deliverables are renamed -- everything else in
     `karaoke_output` (vocals.wav, line_timing_preview.txt, etc.) is
     still shared/overwritten every run, same as before; re-running the
     SAME song is still expected to overwrite its own prior output, this
     only stops DIFFERENT songs from clobbering each other.
  3. Confirmed, not changed: song title/artist already default to
     YouTube's own metadata when left blank at the prompt --
     `prompt_text(f"...[{yt_title}]: ", default=yt_title)` returns
     `default` on a blank answer (`prompt_text()`'s own code, unchanged
     since v8) -- this was already working as the user expected.

Everything else -- v11's JS-runtime error guidance, v10's cookie-
permission fix, v9's bot-check fix, the YouTube-vs-local-file
auto-detection, the rest of the pipeline -- is unchanged from v11.

---- v11 docstring (unchanged, kept for history) ----

Karaoke Video Generator v11
============================
Builds on v10. v10's cookie-permission fix cleared the way for a third,
distinct problem on the same URL: after cookies loaded successfully and
the bot-check passed, the download still failed --
`ERROR: [youtube] ...: Requested format is not available` -- preceded by
two warnings: `Signature solving failed` and `n challenge solving failed
... Ensure you have a supported JavaScript runtime`.

**Root cause (confirmed by reading yt-dlp's own installed source in this
sandbox, not guessed).** YouTube now wraps its audio/video format URLs in
a signature/"n-parameter" challenge that yt-dlp must solve by actually
executing a small piece of JavaScript (yt-dlp calls this system "EJS").
Doing that requires an external JavaScript runtime (Deno by default --
confirmed in yt-dlp's own `YoutubeDL.py`, `self.params['js_runtimes'] =
self.params.get('js_runtimes', {'deno': {}})`, i.e. already enabled by
default, no config needed) to be actually installed and on PATH. Without
one, yt-dlp can't decode the real audio/video URLs at all, silently falls
back to "only images are available," and format selection then fails --
which is exactly what the user's console output showed, in that order.
This is a machine/environment dependency gap, not a code bug, a video
restriction, or anything about this specific URL.

Changes in this version:

  1. `download_youtube_audio()` now passes yt-dlp a custom logger that
     transparently echoes everything to the console exactly as before
     (no behavior change to normal output) but also captures WARNING-
     level messages, so a later, seemingly-generic error can be traced
     back to an earlier warning that actually explains it.
  2. Its error handling gained a third specific branch: a "requested
     format is not available" `DownloadError` immediately preceded by a
     captured "signature solving" / "n challenge solving" / "javascript
     runtime" warning is now recognized and replaced with direct,
     verified installation steps (Deno via Homebrew, plus updating
     yt-dlp's own bundled challenge-solver scripts) instead of the old
     generic private/age-restricted/region-locked guidance, which would
     have been actively misleading here. The existing "sign in ... bot"
     and cookie-permission branches, and the final generic fallback, are
     all unchanged and still checked in the same order.
  3. Startup banner bumped to v11.

Everything else -- v10's cookie-permission fix, v9's bot-check fix, the
YouTube-vs-local-file auto-detection, the optional trim step, the rest of
the pipeline -- is unchanged from v10.

IMPORTANT LIMITATION, still true here too: this cloud sandbox's network
remains blocked from reaching YouTube, so this fix could not be re-run
against the user's actual failing URL from inside this sandbox. What WAS
verified here, directly against yt-dlp's own installed source (version
2026.08.19, present in this sandbox) rather than assumed from docs:
`js_runtimes` defaults to `{'deno': {}}` (Deno auto-enabled, no extra
config required once it's installed); the exact warning text strings
("Signature solving failed", "n challenge solving failed") and the exact
final error text ("Requested format is not available") both come from
yt-dlp's own extractor/core code, confirmed by grepping the installed
package; `report_warning()`/`report_error()` route through a supplied
`logger` object's `.warning()`/`.debug()` methods with the raw message
(no "WARNING:" prefix added by yt-dlp itself in that case), confirming
the capturing-logger design is correct. Also ran the new detection logic
as a unit test against a mocked yt-dlp raising the user's exact real
error text alongside simulated captured warnings matching their exact
console output, and confirmed it routes to the new Deno-install guidance
-- and confirmed it does NOT fire when no such warning was captured
(falls through to the old generic message, unaffected). What could NOT
be verified: whether installing Deno actually resolves the download on
the user's own Mac -- needs confirmation from their next attempt.

---- v10 docstring (unchanged, kept for history) ----

Karaoke Video Generator v10
============================
Builds on v9. v9's browser-cookies fix hit a second real, immediate
problem on the user's very first live retest -- answering "safari" at the
new cookies prompt failed with:

    ERROR: [Errno 1] Operation not permitted:
        '/Users/.../Library/Containers/com.apple.Safari/Data/Library/
         Cookies/Cookies.binarycookies'

This is a distinct, known macOS issue: Safari's cookie database lives
inside its sandboxed app container, and reading it from another process
(Terminal, here) requires that process be granted Full Disk Access --
this has nothing to do with the video, the URL, or anything being
"private" or "restricted". v9's error handling didn't recognize this
failure shape at all, so it fell through to the old generic "private/
age-restricted/region-locked/update yt-dlp" message, which is actively
misleading here (none of those apply).

Changes in this version:

  1. download_youtube_audio()'s exception handling now specifically
     recognizes this "Operation not permitted" / cookie-file-permission
     DownloadError shape and replaces the generic guidance with a direct
     explanation: grant Terminal Full Disk Access (System Settings ->
     Privacy & Security -> Full Disk Access -> add Terminal -> fully quit
     and reopen Terminal, not just the window -> rerun), OR -- often
     faster -- answer the browser-cookies prompt with a different browser
     (e.g. chrome) whose cookie store isn't sandboxed the same way and
     typically doesn't need Full Disk Access at all.
  2. prompt_youtube_cookies_browser()'s prompt text gained a short note
     that Safari specifically may need this extra macOS permission step,
     so this is flagged upfront rather than only after a failure.
  3. Startup banner bumped to v10; docstring's "Run with" updated.

Everything else -- v9's bot-check fix, the YouTube-vs-local-file
auto-detection, the optional trim step, the rest of the pipeline -- is
unchanged from v9.

IMPORTANT LIMITATION, still true here too: this cloud sandbox's network
remains blocked from reaching YouTube, and it also has no macOS
filesystem/Keychain to reproduce this permission error against, so this
fix could not be re-run against the user's actual failing setup from
inside this sandbox. What WAS verified here: `py_compile` clean; the new
error-detection branch was confirmed to correctly match the user's exact
real error text (fed through as a unit test) and NOT match either the
v9 bot-check error text or an unrelated genuine DownloadError (private-
video case), so all three error shapes route to their correct, distinct
guidance. The next real end-to-end confirmation has to come from the
user's own Mac.

---- v9 docstring (unchanged, kept for history) ----

Karaoke Video Generator v9
============================
Builds on v8. v8's YouTube-source feature hit a real, immediate problem on
its very first live test: YouTube's "Sign in to confirm you're not a bot"
anti-automation check, on an ordinary public video with no privacy
restrictions -- not an edge case, a common/expected occurrence when
downloading from a script rather than a real logged-in browser session.

Changes in this version:

  1. New prompt_youtube_cookies_browser() -- a new prompt, asked only on
     the YouTube path, for which browser (if any) you're logged into
     YouTube with (chrome/safari/firefox/edge/brave/opera/vivaldi/whale/
     chromium, blank to skip). If given, yt-dlp reuses that browser's own
     YouTube login cookies (via its `cookiesfrombrowser` option) to get
     past the bot-check, the same fix yt-dlp's own error message points
     to (`--cookies-from-browser`). Blank is a valid, honored answer --
     not every video/session will hit the check, and not everyone wants
     to grant that access every run.
  2. download_youtube_audio() gained a new `cookies_browser` parameter
     wired straight through to yt-dlp's `cookiesfrombrowser` option.
  3. Its error handling now specifically recognizes a "sign in ... bot"
     DownloadError and replaces the old generic "private/age-restricted/
     region-locked" guidance (misleading for this specific failure -- the
     video wasn't restricted at all) with a direct explanation of what's
     actually happening and exactly how to fix it on the next run,
     including a macOS-specific note (Safari's cookie file can need
     Terminal to be granted Full Disk Access) in case the browser-cookies
     fix alone isn't enough.
  4. Startup banner bumped to v9; docstring's "Run with" updated.

Everything else -- the YouTube-vs-local-file auto-detection, the optional
trim step, the rest of the pipeline -- is unchanged from v8.

IMPORTANT LIMITATION, still true here too: this cloud sandbox's network
remains blocked from reaching YouTube, so this fix could not be re-run
against the user's actual failing URL from inside this sandbox either.
What WAS verified here: `py_compile` clean; confirmed `cookiesfrombrowser`
is the correct yt-dlp option name and that a 1-tuple `(browser_name,)` is
a valid value for it by reading yt-dlp's own cookie-handling source
directly (`yt_dlp.cookies._parse_browser_specification`, which defaults
profile/keyring/container to None when only browser_name is given);
confirmed `"safari"`, `"chrome"`, etc. are in yt-dlp's own
`SUPPORTED_BROWSERS` set; and confirmed the new "sign in ... bot" error
path is reached correctly by feeding the exact error text the user's own
failed run produced through the updated exception handler as a unit test.
The next real end-to-end confirmation has to come from the user's own Mac.

---- v8 docstring (unchanged, kept for history) ----

Karaoke Video Generator v8
============================
Builds on v7. Adds an alternative input source: a YouTube URL, as an option
alongside (not a replacement for) supplying a local video/audio file --
useful for building out a song library without having to manually source
and download each file first.

Changes in this version:

  1. New download_youtube_audio(url, out_dir), using the `yt-dlp` package
     (pip install yt-dlp -- also requires ffmpeg, which this pipeline
     already needs). Downloads the best available AUDIO track only and
     converts it to a wav via yt-dlp's own ffmpeg postprocessor -- no video
     is downloaded or kept, since nothing downstream in this pipeline has
     ever used the source's video content (confirmed back when v4 verified
     mp3 input works exactly the same as mp4: only the audio matters).
     Returns the audio path plus YouTube's own title/uploader metadata,
     used only as *default* values for the song-info prompts (title/
     artist) -- never trusted blindly, you can still type over them.
  2. The very first prompt now accepts EITHER a local file path OR a
     YouTube URL, auto-detected (new prompt_video_or_youtube() /
     looks_like_url()) -- no separate y/n toggle needed. Local-file users
     see no change in behavior at all; the existing extract_clip() path is
     untouched.
  3. New optional trim step, but ONLY offered for the YouTube path (new
     trim_audio_file()). Reasoning: local files supplied so far have
     already been pre-clipped to just the song by the user, which is why
     the trim prompts were removed back in v3 -- but a YouTube download is
     typically the full uploaded video (intro talk, ads, non-song outro,
     etc.), so trimming is likely to actually be needed there. Implemented
     as a clean ffmpeg re-encode of the downloaded wav (not a stream-copy
     cut), so the trim lands on the exact requested second rather than the
     nearest keyframe -- irrelevant for stream-copying a video, but matters
     for an audio-only re-encode.
  4. Startup banner bumped to v8; docstring's "Run with" updated.

IMPORTANT LIMITATION, disclosed rather than glossed over: this cloud
sandbox's network is blocked from reaching YouTube (same category of
restriction previously found for HuggingFace/Meta CDN model downloads --
confirmed here too via a direct yt-dlp connectivity test, which failed
with a proxy/403 error). That means the actual download step could NOT be
live-tested end-to-end in this sandbox the way v4-v7's features were.
What WAS verified here: `pip install yt-dlp` succeeds and `import yt_dlp`
works; the code was syntax-checked (py_compile) and reviewed function-by-
function against yt-dlp's documented API; the local-file code path (the
majority of the script, completely unchanged from v7) continues to pass
py_compile and is untouched logically. The YouTube download itself should
work fine on your Mac, which has already run this pipeline successfully
multiple times and has full internet access -- but please treat the first
real YouTube run as a genuine first test, the way any new feature would
be, rather than as something already proven end-to-end.

---- v7 docstring (unchanged, kept for history) ----

Karaoke Video Generator v7
============================
Builds on v6. Real duet testing on "Teri Baaton Mein Aisa Uljha Jiya"
(4 actual singers: 2 male, 2 female) showed the pitch-based voice
classifier getting several lines wrong -- but analyzing the diff between
the auto-generated line_timing_preview.txt and the user's hand-corrected
copy showed something important: the errors were NOT random noise, they
consistently hit specific melodic phrases every time those phrases
repeated (e.g. "Rakh loon saja ke" wrong both times it's sung; "Aaja gale
lag jaa" correct both times) while other phrases were reliably correct on
every occurrence, including one that correctly resolved MALE three times
and FEMALE on its one genuinely-female occurrence. That's the fingerprint
of the known, structural limitation of pitch-only classification: it can
only ever split "higher" from "lower," never tell apart two different
people, so a singer's own higher notes on a particular phrase will always
risk crossing into the other cluster -- no amount of threshold-tuning
fixes that, since the signal itself doesn't carry identity information.
With 4 actual singers instead of 2, this is fundamentally out of reach for
a 2-cluster pitch split regardless of tuning.

Rather than keep chasing that with more pitch heuristics, this version
adds a way to correct the classifier's output by hand -- fast and fully
reliable, since a human glancing at a 25-line file can do in a minute what
pitch-only clustering structurally cannot do at all:

  1. New read_voice_overrides() / apply_voice_overrides(). After a run,
     line_timing_preview.txt (already generated automatically) can be
     hand-edited to fix any wrong [MALE]/[FEMALE] tags, then fed back in
     on a subsequent run via a new prompt ("Do you have a hand-corrected
     voice-assignment file..."). Overrides are matched strictly by line
     ORDER, not fuzzy text matching -- a line-count mismatch hard-fails
     (refuses to guess), and a text mismatch on an individual line prints
     a loud warning but doesn't block the run, since minor transliteration
     differences between runs are expected. Applied right after voice
     classification, before the preview file is regenerated, so a
     corrected run's own preview.txt already reflects the fix.
  2. Verified directly against the user's real 25-line correction: loaded
     the original run's output as synthetic lines, applied the user's
     corrected file as an override, and confirmed exactly the 6 genuinely-
     wrong lines changed (matching the user's manual diff) and the other
     19 were left untouched, with zero false text-mismatch warnings.
     Also verified both failure paths (line-count mismatch, malformed
     override line) raise a clear error instead of silently misapplying.

Everything from v6 (flag_slow_lines, ad-lib coloring) and v5 (Both
removed, panel/legend repositioning, single-word duration capping) is
unchanged -- see v6's docstring below.

---- v6 docstring (unchanged, kept for history) ----

Karaoke Video Generator v6
============================
Builds on v5. v5's chorus-hum fix (capping one word's own duration) turned
out not to cover a real-world case: a wordless ~17s chorus/mutter passage
got almost entirely absorbed into a short *neighboring* line instead (a
4-word line stretched to 21+ seconds), while a single-word placeholder like
"(Chorus)" meant to anchor that passage got squeezed to under a second.
Root cause (confirmed by reading the forced-aligner's actual source, not
guessing): it does true Viterbi forced alignment across the ENTIRE song in
one pass -- every character token must be placed somewhere, matched to
wherever the acoustic model finds the strongest signal for that letter's
*sound*. A hum/mutter passage is almost all vowel/nasal sound with very
little hard-consonant content, so a consonant-heavy placeholder word (like
"chorus" itself -- "ch", "r", "s") finds almost no acoustic support in it
and gets starved out in favor of neighboring real words, even though those
words don't match the hum either -- they're just relatively less bad.

Changes in this version:

  1. New flag_slow_lines(), wired in right after cap_anomalous_word_durations().
     Detection-only (prints a console warning, never resizes/moves anything,
     safe for unattended runs): flags any line whose words-per-second pace is
     far below the song's typical pace -- the whole-LINE-level symptom of the
     same root cause cap_anomalous_word_durations() catches at the single-word
     level. On the real case that prompted this, it correctly and only
     flagged the two genuinely broken lines out of 53.
  2. New ad-lib/chorus-filler line support. Any lyrics line wrapped in
     parentheses (the existing convention, e.g. "(excuse me)") now renders in
     a new, distinct muted color (Config.ADLIB_COLOR) instead of normal solo
     or voice-based colors, so it reads at a glance as filler rather than a
     real lyric to sing precisely. Takes priority over ENABLE_VOICE_COLORING.
     Combined with (1)'s diagnosis, the recommended fix for a real chorus/hum
     passage is no longer a single descriptive placeholder word -- it's
     several short, repeated, vowel-heavy lines that actually resemble the
     hum sound (e.g. multiple "(Aa Aa Aa Aa)" lines instead of one "(Chorus)"),
     which both displays correctly AND gives the aligner far more evenly
     distributed acoustic matches to lock onto.

Everything from v5 (Both removed, panel/legend repositioning, single-word
duration capping) is unchanged -- see that version's docstring below.

---- v5 docstring (unchanged, kept for history) ----

Builds on v4. Changes in this version, from real-world duet testing on a
second song:

  1. The "Both" duet category has been removed. v4's Both-detection (pitch
     near the Male/Female midpoint, or lower pyin confidence than the song's
     average) mislabeled genuine Male and Female lines as Both on a real
     duet test, and there's no reliable audio signal in this pipeline for
     "two voices at once" vs. "one voice, ambiguous/low-confidence" -- so
     every line is now assigned strictly to the nearer of the two pitch
     clusters, Male or Female, full stop. Lines close to the midpoint are
     still printed as a borderline spot-check note, but are not rendered
     differently. See classify_voices() docstring for the full rationale.
  2. The lyrics panel, progress bar, countdown badge, and voice legend have
     all been moved up via Config.PANEL_CENTER_Y (600 -> 560), to use spare
     space near the background's title and stop the legend from overlapping
     the microphone graphic near the bottom of the background. Unlike v4,
     this wasn't just a flat "2 line-slots up" arithmetic shift -- it was
     checked directly against the actual UKKaraoke_Background.png (a test
     render was generated and visually inspected) so the panel clears the
     title text and the legend clears the mic with real margin on both. See
     the PANEL_CENTER_Y config comment for a known, pre-existing trade-off
     this didn't attempt to fix (the countdown badge briefly touching the
     title during a long lead-in/instrumental gap).
  3. Fixed a real bug where a wordless chorus hum/ad-lib (with no matching
     text in the lyrics file) got absorbed by the forced aligner into the
     boundary of the nearest real word, stretching that word's measured
     duration -- and therefore its color-fill sweep -- far beyond how long
     it's actually sung. New cap_anomalous_word_durations() caps any word
     whose duration exceeds 4x the song's median word duration and
     recomputes its line's end time, so the display just holds on the
     finished line (like an ordinary instrumental gap) instead of
     stretching the sweep. Flagged words are printed to the console; the
     more robust long-term fix is still adding a placeholder lyrics line
     (e.g. "(humming)") for any such passage, the same way ad-lib lines
     like "(excuse me)" are handled.

Run with:  python karaoke_generator_v9.py
See README_SETUP.md for installation (same steps as before).
"""

import os
import re
import sys
import json
import wave
import subprocess
import contextlib
from pathlib import Path

import numpy as np

try:
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

# ============================================================================
# CONFIG
# ============================================================================

class Config:
    OUT_W, OUT_H = 1920, 1080
    FPS = 24
    OUTPUT_DIR = "karaoke_output"

    BACKGROUND_IMAGES = ["UK-Karaoke_Background.png"]

    TICKER_TEXT = "LIKE, SUBSCRIBE, MAKE REQUESTS FOR YOUR FAVORITE KARAOKE SONG ON THE CHANNEL     •     "
    TICKER_SPEED_PX_PER_SEC = 120
    SHOW_TICKER = True

    FONT_CANDIDATES_BOLD = [
        "/Library/Fonts/NotoSansDevanagari-Bold.ttf",
        "/System/Library/Fonts/Supplemental/NotoSansDevanagari-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
    ]
    FONT_CANDIDATES_REGULAR = [
        "/Library/Fonts/NotoSansDevanagari-Regular.ttf",
        "/System/Library/Fonts/Supplemental/NotoSansDevanagari-Regular.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
    ]
    LYRIC_FONT_SIZE = 38
    TICKER_FONT_SIZE = 26

    # --- Lyrics panel ---
    # VISIBLE_LINES lines are shown on screen at once, scrolling up by one
    # slot at a time. PANEL_H should comfortably fit VISIBLE_LINES rows at
    # LINE_SLOT_HEIGHT spacing -- default here assumes a background with a
    # generously tall cleared middle section; tune PANEL_H / PANEL_CENTER_Y
    # to match your actual background image.
    #
    # Moved up from the original 600 default, per feedback that there was
    # spare room below the background's title and the legend/mic image at
    # the bottom were overlapping. NOTE: a literal 200px (2 line-slot) shift
    # was tried first but made the panel cover the "UK-Karaoke" title text
    # itself -- this default (560) was instead checked directly against the
    # actual UKKaraoke_Background.png (rendered + visually inspected) so the
    # panel clears the title and the legend clears the mic graphic with a
    # comfortable margin on both. One remaining, pre-existing trade-off
    # (present in v4 too, not new here): the countdown badge briefly
    # overlaps the tail of the title text during a long lead-in/instrumental
    # gap, since there isn't enough vertical room on this background to fit
    # badge + bar + panel + legend without the badge or the panel touching
    # something -- clearing the panel/legend (the two things you flagged)
    # was prioritized. Shrink COUNTDOWN_BADGE_SIZE or reposition the badge
    # to a corner if this bothers you.
    VISIBLE_LINES = 4
    PANEL_W, PANEL_H = 1450, 460
    PANEL_CENTER_Y = 560
    LINE_SLOT_HEIGHT = 100
    SCROLL_TRANSITION_SECONDS = 0.6

    # A line whose rendered text (at LYRIC_FONT_SIZE, centered in the panel)
    # would be wider than PANEL_W * MAX_LINE_WIDTH_FRACTION gets split into
    # two or more shorter lines by split_long_lines() -- draw_line() below
    # does not wrap text, so anything wider than the panel just gets
    # silently clipped off both edges at render time otherwise (confirmed
    # real-world case: a Whisper segment spanning several sentences with no
    # natural break clipped "shimmering" -> "himmering" and "the" -> "th").
    # Leaves a bit of margin on each side rather than exactly PANEL_W so a
    # split-to-fit line doesn't look like it's touching the panel's edges.
    MAX_LINE_WIDTH_FRACTION = 0.92

    # --- Word coloring: solo (non-duet) songs ---
    # Not-yet-sung words are a dim/muted gray, already-sung words crisp
    # white, and the currently-singing word the bright gold highlight.
    SUNG_COLOR = (255, 255, 255, 255)
    UPCOMING_COLOR = (115, 115, 128, 255)
    SOLO_ACTIVE_COLOR = (255, 205, 90, 255)

    # --- Duet voice coloring (opt-in -- see the y/n prompt in main()) ---
    # For duets, BOTH the not-yet-sung state and the currently-singing word
    # are colored by voice, so the singer can see who's up before a line
    # starts, not just at the moment it's sung: not-yet-sung words show the
    # "UPCOMING" shade below, the current word brightens to the "ACTIVE"
    # shade of the same hue, and once sung a word always turns SUNG_COLOR
    # (white) above, regardless of voice.
    #
    # Male/Female only for now -- a third "Both" (sung together) category
    # was tried and removed: there's no reliable audio signal in this
    # pipeline for "two voices at once" (a monophonic pitch tracker can't
    # really tell that apart from "one voice, ambiguous note" or "one voice,
    # low tracking confidence"), and on a real duet test it mislabeled
    # genuine male/female lines as "Both." Revisit only if a better
    # detection signal turns up.
    VOICE_COLORS = {
        "MALE":   {"UPCOMING": (35, 105, 205, 255),  "ACTIVE": (120, 190, 255, 255)},   # blue
        "FEMALE": {"UPCOMING": (170, 20, 90, 255),   "ACTIVE": (255, 90, 165, 255)},    # dark pink
    }
    VOICE_LABELS = {"MALE": "Male", "FEMALE": "Female"}
    ENABLE_VOICE_COLORING = False  # set True at runtime only if the song is a confirmed duet
    # Lines within this many semitones of the midpoint between the two
    # voice clusters are still assigned MALE/FEMALE (nearer one wins) but
    # printed as a borderline note for you to spot-check -- informational
    # only, does not change rendering.
    VOICE_BORDERLINE_MARGIN_SEMITONES = 1.0

    # --- Voice legend (shown just below the lyrics panel for duets) ---
    LEGEND_FONT_SIZE = 30
    LEGEND_MARGIN_BELOW_PANEL = 18
    LEGEND_GAP_PX = 60

    # --- Ad-lib / chorus-filler lines ---
    # Any lyrics line wrapped in parentheses, e.g. "(excuse me)" or
    # "(Aa Aa Aa Aa)", is treated as filler -- background chorus muttering,
    # hums, ad-libs -- rather than a line to sing along to precisely. It
    # renders in this distinct muted palette instead of the normal solo
    # (gray/gold/white) or voice-based (blue/pink) colors, so it's visually
    # obvious at a glance that it's not a real lyric. Takes priority over
    # ENABLE_VOICE_COLORING -- an ad-lib line always uses this palette
    # regardless of which voice it got classified as.
    ADLIB_COLOR = {
        "UPCOMING": (95, 95, 108, 255),    # dim neutral gray
        "ACTIVE":   (175, 165, 195, 255),  # muted lavender
        "SUNG":     (150, 150, 160, 255),  # muted light gray -- deliberately NOT
                                            # pure white, so it stays visually
                                            # distinct from real sung lyrics even
                                            # after this line finishes
    }

    PANEL_BG_COLOR = (8, 6, 10, 165)
    PANEL_OUTLINE_COLOR = (200, 160, 90, 120)

    SHOW_PROGRESS_BAR = True
    PROGRESS_BAR_HEIGHT = 8
    PROGRESS_BAR_MARGIN_ABOVE_PANEL = 14
    PROGRESS_BAR_BG_COLOR = (255, 255, 255, 40)
    PROGRESS_BAR_FILL_COLOR = (255, 205, 90, 230)

    COUNTDOWN_GAP_THRESHOLD = 3.0
    COUNTDOWN_LEAD_SECONDS = 3
    COUNTDOWN_COLOR = (255, 205, 90, 255)
    COUNTDOWN_FONT_SIZE = 110
    COUNTDOWN_MARGIN_ABOVE_PANEL = 24
    COUNTDOWN_BADGE_SIZE = 130
    COUNTDOWN_BADGE_BG_COLOR = (8, 6, 10, 190)
    COUNTDOWN_BADGE_OUTLINE_COLOR = (200, 160, 90, 160)

    WHISPER_MODEL_SIZE = "medium"
    WHISPER_LANGUAGE = None
    TRANSLITERATE_NON_LATIN = True

    FORCED_ALIGN_LANGUAGE = "hin"

    # A raw Whisper segment is dropped as "likely instrumental hallucination"
    # only if BOTH of these indicate low confidence -- avg_logprob alone
    # (the model's confidence in the exact words it transcribed) isn't a
    # reliable-enough signal by itself: a real but quietly-sung vocal
    # entrance right after a long instrumental passage can legitimately
    # score a low avg_logprob while still being real singing, not
    # hallucination (confirmed with a real example: Whisper transcribed
    # "On a dark desert highway, cool wind in my hair," -- genuinely
    # correct -- right after a long instrumental intro, yet Whisper's own
    # no_speech_prob for that exact segment was 0.65, i.e. Whisper itself
    # was not at all sure there was speech there despite getting it right).
    # no_speech_prob (Whisper's own estimate of "is there even speech in
    # this segment at all") is the more direct hallucination signal, so
    # BOTH thresholds must be crossed before a segment is discarded --
    # this is what caused a real, correctly-sung opening line to be
    # wrongly dropped as hallucination on a "Hotel California" run (a
    # ~52-second pure-instrumental intro before the first word).
    MIN_AVG_LOGPROB = -3.0
    MAX_NO_SPEECH_PROB_FOR_DROP = 0.85
    MERGE_SEGMENT_GAP = 0.8

    DEMUCS_MODEL = "htdemucs"

    # Advanced: set these directly if you ever need to trim (prompts removed)
    TRIM_START_SEC = 0.0
    TRIM_END_SEC = None

    # --- Thumbnail ---
    THUMB_W, THUMB_H = 1280, 720
    THUMB_TITLE_FONT_SIZE = 92
    THUMB_SUBTITLE_FONT_SIZE = 46
    THUMB_TITLE_COLOR = (255, 205, 90, 255)
    THUMB_SUBTITLE_COLOR = (255, 255, 255, 255)
    THUMB_TEXT_STROKE_WIDTH = 4
    THUMB_TEXT_STROKE_COLOR = (8, 6, 10, 255)


# ============================================================================
# Utilities
# ============================================================================

def run(cmd, **kwargs):
    print(f"  $ {' '.join(str(c) for c in cmd)}")
    return subprocess.run(cmd, check=True, **kwargs)


def get_device():
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def prompt_path(prompt_text, must_exist=True):
    while True:
        raw = input(prompt_text).strip().strip('"').strip("'")
        if not raw:
            print("  Please enter a path.")
            continue
        p = Path(raw).expanduser()
        if must_exist and not p.exists():
            print(f"  File not found: {p}")
            continue
        return p


def prompt_text(prompt_str, default=""):
    raw = input(prompt_str).strip()
    return raw if raw else default


def prompt_yes_no(prompt_str, default=False):
    raw = input(prompt_str).strip().lower()
    if not raw:
        return default
    return raw.startswith("y")


# ============================================================================
# Step 0 (new in v8): YouTube as an alternative input source
# ============================================================================

def looks_like_url(s):
    """True if the user's input to the source prompt looks like a URL
    rather than a local file path -- used to auto-detect which of the two
    supported input kinds was given, with no separate y/n toggle needed."""
    s = s.strip().lower()
    return (
        s.startswith("http://") or s.startswith("https://")
        or "youtube.com/" in s or "youtu.be/" in s
    )


def prompt_video_or_youtube(prompt_str):
    """Same first prompt as v7's video-path prompt, but now also accepts a
    YouTube URL -- auto-detected via looks_like_url(), so there's no extra
    prompt or mode switch for local-file users to trip over. Returns
    ("local", Path) or ("youtube", url_string)."""
    while True:
        raw = input(prompt_str).strip().strip('"').strip("'")
        if not raw:
            print("  Please enter a file path or a YouTube URL.")
            continue
        if looks_like_url(raw):
            return "youtube", raw
        p = Path(raw).expanduser()
        if not p.exists():
            print(f"  File not found: {p}")
            continue
        return "local", p


#: Browsers yt-dlp can pull a YouTube login session's cookies from, to get
#: past YouTube's "Sign in to confirm you're not a bot" anti-bot check --
#: this is now a COMMON failure, not an edge case (confirmed on the very
#: first real-world test of this feature: a plain, public, non-restricted
#: video still hit it). See prompt_youtube_cookies_browser() / the
#: cookies_browser param below.
YT_DLP_SUPPORTED_BROWSERS = (
    "chrome", "safari", "firefox", "edge", "brave", "opera", "vivaldi",
    "whale", "chromium",
)


def prompt_youtube_cookies_browser():
    """Asks which browser (if any) the user is logged into YouTube with, so
    yt-dlp can reuse that browser's cookies to get past YouTube's bot-check.

    Why this exists: v8's very first real-world test hit
    'Sign in to confirm you're not a bot' on an ordinary, public, non-
    restricted video -- not an edge case tied to a specific video's privacy
    settings, but YouTube's general anti-automation check, which yt-dlp's
    own docs say cookies-from-a-real-browser is the standard fix for. Blank
    is a valid answer (skips cookies entirely) since some videos/sessions
    won't need it and not everyone wants to grant that access -- but if the
    download then fails with the same 'sign in' error, re-running with a
    browser name here is the fix.
    """
    raw = input(
        "\nWhich browser are you logged into YouTube with, so yt-dlp can "
        f"reuse its cookies to get past YouTube's bot-check "
        f"({'/'.join(YT_DLP_SUPPORTED_BROWSERS)}, blank to skip). Note: on "
        f"macOS, Safari's cookie file may require Terminal to be granted "
        f"Full Disk Access (System Settings -> Privacy & Security -> Full "
        f"Disk Access) -- chrome is often simpler if you hit that: "
    ).strip().lower()
    if not raw:
        return None
    if raw not in YT_DLP_SUPPORTED_BROWSERS:
        print(f"  '{raw}' isn't one of yt-dlp's supported browsers -- skipping cookies.")
        return None
    return raw


def download_youtube_audio(url, out_dir, cookies_browser=None):
    """Downloads only the AUDIO track from a YouTube URL via yt-dlp and
    converts it to a wav ready for the rest of the pipeline. No video is
    downloaded or kept -- confirmed elsewhere in this pipeline (back in
    v4, testing mp3 vs mp4 input) that nothing downstream ever uses the
    source's video content, only its audio, so there's no reason to pull
    or store a video stream at all here.

    Requires the `yt-dlp` package (pip install yt-dlp) and ffmpeg (already
    a requirement for the rest of this pipeline). Raises RuntimeError with
    a plain-language explanation on any failure -- missing dependency,
    network/availability problems, or a post-processing failure -- rather
    than letting a raw yt-dlp traceback surface, since none of those are
    something this script can retry or work around on its own.

    cookies_browser: optional browser name (one of YT_DLP_SUPPORTED_BROWSERS)
    to pull YouTube login cookies from, to get past YouTube's bot-check --
    see prompt_youtube_cookies_browser()'s docstring for why this is needed
    even for ordinary public videos.

    Returns (audio_path, title, uploader). title/uploader come straight
    from YouTube's own video metadata and are used ONLY as pre-filled
    *defaults* for the song-info prompts later (you can still type over
    them) -- never assumed correct or complete.
    """
    try:
        import yt_dlp
    except ImportError:
        raise RuntimeError(
            "The 'yt-dlp' package isn't installed. Install it and try again:\n"
            "    pip install yt-dlp\n"
            "(this also needs ffmpeg on your PATH, which the rest of this "
            "pipeline already requires)."
        )

    out_template = str(out_dir / "youtube_download.%(ext)s")
    # Captures yt-dlp's own WARNING-level messages (e.g. "Signature solving
    # failed" / "n challenge solving failed") so a later, seemingly-unrelated
    # error ("Requested format is not available") can be correctly attributed
    # back to its real cause instead of getting generic private/region-locked
    # guidance. Everything is still echoed to the console exactly as before --
    # this only adds capturing on top, it doesn't suppress yt-dlp's normal
    # progress output.
    captured_warnings = []

    class _WarningCapturingLogger:
        def debug(self, message):
            print(message)

        def warning(self, message):
            captured_warnings.append(message)
            print(f"WARNING: {message}")

        def error(self, message):
            print(f"ERROR: {message}")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": out_template,
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
            "preferredquality": "0",
        }],
        "noplaylist": True,
        "logger": _WarningCapturingLogger(),
    }
    if cookies_browser:
        # 1-tuple is enough -- yt-dlp fills in profile/keyring/container as
        # None, meaning "default profile, OS-default keyring, no container".
        ydl_opts["cookiesfrombrowser"] = (cookies_browser,)

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
    except yt_dlp.utils.DownloadError as e:
        msg = str(e)
        if "requested format is not available" in msg.lower() and any(
            "javascript runtime" in w.lower()
            or "signature solving" in w.lower()
            or "n challenge solving" in w.lower()
            for w in captured_warnings
        ):
            raise RuntimeError(
                f"YouTube's audio links are locked behind a signature/n-"
                f"challenge that yt-dlp couldn't solve without a working "
                f"JavaScript runtime, which is why only image formats ended "
                f"up available:\n    {e}\n"
                f"This is NOT a restriction on this specific video -- yt-dlp "
                f"warned just above this error ('Signature solving failed' / "
                f"'n challenge solving failed ... Ensure you have a "
                f"supported JavaScript runtime'). Fix, on a Mac:\n"
                f"  1. Install Deno (yt-dlp's recommended runtime):\n"
                f"       brew install deno\n"
                f"     (or see https://docs.deno.com/runtime/getting_started/"
                f"installation/ -- version 2.3.0+ needed)\n"
                f'  2. Update yt-dlp so it has its challenge-solver scripts:\n'
                f'       pip install -U "yt-dlp[default]"\n'
                f"  3. Rerun this script -- no prompt or setting to change; "
                f"yt-dlp looks for Deno on your PATH automatically."
            )
        if "sign in" in msg.lower() and "bot" in msg.lower():
            raise RuntimeError(
                f"YouTube is asking to confirm you're not a bot:\n    {e}\n"
                f"This is a common, general YouTube anti-automation check --"
                f" it doesn't mean anything is wrong with this specific "
                f"video or URL. The fix is re-running this script and, at "
                f"the browser-cookies prompt, entering a browser you're "
                f"currently logged into YouTube with (chrome or safari are "
                f"usually the easiest on a Mac). If that still fails on "
                f"macOS specifically, the browser's cookie file may need "
                f"Full Disk Access granted to Terminal (System Settings -> "
                f"Privacy & Security -> Full Disk Access)."
            )
        if "operation not permitted" in msg.lower() and (
            "cookie" in msg.lower() or cookies_browser
        ):
            browser_label = cookies_browser or "the browser"
            raise RuntimeError(
                f"macOS blocked access to {browser_label}'s cookie file "
                f"(Operation not permitted):\n    {e}\n"
                f"This isn't about the video -- it's Terminal not having "
                f"permission to read that browser's cookie database yet. "
                f"Two ways to fix it, either works:\n"
                f"  1. Grant Full Disk Access: System Settings -> Privacy "
                f"& Security -> Full Disk Access -> add Terminal (the app "
                f"you're running this script from) -> then fully QUIT and "
                f"reopen Terminal (not just close the window) -> rerun.\n"
                f"  2. Or, at the browser-cookies prompt on the next run, "
                f"try a different browser you're logged into YouTube with "
                f"(e.g. chrome) -- some browsers' cookie stores aren't "
                f"sandboxed the way Safari's is and don't need Full Disk "
                f"Access at all."
            )
        raise RuntimeError(
            f"Could not download audio from that YouTube URL:\n    {e}\n"
            f"Common causes: the video is private, age-restricted, region-"
            f"locked, or was removed; the URL is wrong; or yt-dlp itself "
            f"needs updating (YouTube changes things periodically) -- try:\n"
            f"    pip install -U yt-dlp"
        )

    audio_path = out_dir / "youtube_download.wav"
    if not audio_path.exists():
        raise RuntimeError(
            f"yt-dlp reported success but the expected output file "
            f"({audio_path}) wasn't created. This usually means the audio "
            f"post-processing step failed -- check that ffmpeg is on your "
            f"PATH and try again."
        )

    title = (info or {}).get("title") or ""
    uploader = (info or {}).get("uploader") or ""
    duration = (info or {}).get("duration")
    print(f"  Downloaded: \"{title}\"" + (f" by {uploader}" if uploader else ""))
    if duration:
        print(f"  Duration: {int(duration) // 60}:{int(duration) % 60:02d}")

    return audio_path, title, uploader


def trim_audio_file(audio_path, out_dir, start_sec=0.0, end_sec=None):
    """Trims a wav file to [start_sec, end_sec] via a clean ffmpeg
    re-encode -- used only for the YouTube-sourced path. Unlike
    extract_clip()'s stream-copy trim (fine for a pre-clipped local video,
    where cutting on a keyframe boundary is an acceptable trade-off for
    speed), this re-encodes, since a YouTube download is typically NOT
    pre-clipped and the cut point needs to land on the exact requested
    second, not the nearest keyframe -- re-encoding a wav is cheap enough
    that there's no real cost to doing it properly here.
    """
    trimmed_path = out_dir / "youtube_download_trimmed.wav"
    cmd = ["ffmpeg", "-y", "-i", str(audio_path)]
    if start_sec:
        cmd += ["-ss", str(start_sec)]
    if end_sec:
        cmd += ["-to", str(end_sec)]
    cmd += ["-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", str(trimmed_path)]
    run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return trimmed_path


# ============================================================================
# Step 1: Extract audio (trim removed from prompts; Config knobs remain)
# ============================================================================

def extract_clip(video_path, out_dir, start_sec=0.0, end_sec=None):
    clip_path = out_dir / "clip.mp4"
    cmd = ["ffmpeg", "-y", "-i", str(video_path)]
    if start_sec:
        cmd += ["-ss", str(start_sec)]
    if end_sec:
        cmd += ["-to", str(end_sec)]
    cmd += ["-c", "copy", str(clip_path)]
    run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    audio_path = out_dir / "clip_audio.wav"
    run([
        "ffmpeg", "-y", "-i", str(clip_path), "-vn",
        "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", str(audio_path)
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    return clip_path, audio_path


# ============================================================================
# Step 2: Separate vocals from instrumental using Demucs
# ============================================================================

def separate_audio(audio_path, out_dir, device):
    sep_dir = out_dir / "separated"
    cmd = [
        sys.executable, "-m", "demucs",
        "--two-stems=vocals",
        "-n", Config.DEMUCS_MODEL,
        "-d", device,
        "-o", str(sep_dir),
        str(audio_path),
    ]
    run(cmd)

    stem = audio_path.stem
    vocals = sep_dir / Config.DEMUCS_MODEL / stem / "vocals.wav"
    instrumental = sep_dir / Config.DEMUCS_MODEL / stem / "no_vocals.wav"
    if not vocals.exists() or not instrumental.exists():
        raise FileNotFoundError(f"Demucs output not found under {sep_dir}")
    return vocals, instrumental


# ============================================================================
# Step 3: Forced alignment (fixed, same as v2) + Whisper fallback
# ============================================================================

def check_vocab_coverage(full_text, language, model_path="MahmoudAshraf/mms-300m-1130-forced-aligner"):
    from ctc_forced_aligner import preprocess_text
    from transformers import AutoTokenizer

    tokens_starred, text_starred = preprocess_text(full_text, romanize=True, language=language)
    tokens = [t for t in tokens_starred if t != "<star>"]
    words = [t for t in text_starred if t != "<star>"]
    assert len(tokens) == len(words), (
        f"preprocess_text produced {len(tokens)} tokens for {len(words)} words -- "
        f"unexpected internal mismatch, cannot safely proceed."
    )

    tok = AutoTokenizer.from_pretrained(model_path, word_delimiter_token=None)
    dictionary = {k.lower(): v for k, v in tok.get_vocab().items()}

    problems = []
    for w, tk in zip(words, tokens):
        chars = tk.split(" ")
        bad = [c for c in chars if c not in dictionary]
        if bad:
            problems.append((w, tk, bad))
    return problems


_ALIGNMENT_QUOTE_CHARS = '"“”'  # straight " and curly "smart" double quotes only


def _strip_alignment_noise_chars(text):
    """Removes characters that carry no acoustic/singable signal but can
    break the forced-aligner's vocab pre-flight check when they show up as
    their own orphaned token -- confirmed directly against a real user
    lyrics file: a word with a trailing straight double-quote ('1969"')
    and a standalone double-quote used as its own "word" (from a stray
    space before a closing quote, e.g. `"Relax, " said...`) both romanized
    to an empty string and failed the vocab check, aborting forced
    alignment entirely and silently falling back to a far less accurate
    proportional-block timing method for the WHOLE song -- not just the
    quoted words.

    Deliberately narrow in scope: only straight/curly DOUBLE quotes are
    stripped. Apostrophes/single quotes are left untouched -- confirmed
    from the same real lyrics file that contractions using a straight
    apostrophe ("haven't", "thinkin'", "livin'") were NOT flagged as
    vocab problems, so there's no evidence they need this treatment, and
    no reason to touch them defensively.
    """
    for ch in _ALIGNMENT_QUOTE_CHARS:
        text = text.replace(ch, "")
    return text


def forced_align_lyrics(vocals_path, lyric_lines_text, language, device, out_dir=None, vocal_window=None):
    import torch
    from ctc_forced_aligner import (
        load_audio, load_alignment_model, generate_emissions,
        preprocess_text, get_alignments, get_spans, postprocess_results,
    )

    # Build a cleaned copy of the lyrics used ONLY for the vocab check and
    # the actual alignment call -- quote characters stripped (see
    # _strip_alignment_noise_chars docstring for why). The ORIGINAL
    # lyric_lines_text (with quotes intact) is still used below for every
    # line's displayed "text" field and is_adlib_line() check, so on-screen
    # captions/console output are unaffected; only the audio-alignment
    # input text changes. Per-line word counts are computed from this same
    # cleaned text, so they stay consistent with what the aligner actually
    # sees and receives back.
    alignment_lyric_lines = [
        " ".join(_strip_alignment_noise_chars(lt).split()) for lt in lyric_lines_text
    ]
    stripped_count = sum(
        1 for orig, clean in zip(lyric_lines_text, alignment_lyric_lines) if orig != clean
    )
    if stripped_count:
        print(f"  Note: removed quote character(s) from {stripped_count} lyrics line(s) before "
              f"alignment (quotes carry no sung sound and can break the aligner's vocab check) -- "
              f"on-screen captions are unaffected, this only changes what's fed to the aligner.")

    full_text = " ".join(alignment_lyric_lines)

    print("  Pre-flight: checking lyrics text against aligner vocabulary...")
    problems = check_vocab_coverage(full_text, language)
    if problems:
        print(f"  WARNING: {len(problems)} word(s) contain characters outside the aligner's "
              f"vocabulary after romanization -- these WILL desync alignment for this word and "
              f"everything after it. Fix the lyrics text for these words before proceeding:")
        for w, tk, bad in problems:
            print(f"    word='{w}' romanized='{tk}' bad_chars={bad}")
        print("  Common cause: a numeral (e.g. \"1969\") often has no romanized form at all -- try "
              "spelling it out in words (e.g. \"nineteen sixty-nine\") in the lyrics file instead.")
        raise ValueError(f"{len(problems)} word(s) failed the vocab pre-flight check -- see above.")
    print("  Pre-flight OK.")

    # --- Optional: narrow the aligner's input audio to the coarse
    # vocal-activity window detected earlier from raw pre-separation audio
    # (see detect_vocal_window()). This is purely an anti-drift measure for
    # the forced-alignment path: a long silent/instrumental lead-in or
    # ad-lib-heavy outro with no matching lyrics text gives the aligner
    # nothing to anchor to there, which is what produced the non-constant
    # timing drift seen on "Hotel California" (~52s pure instrumental
    # intro). Trimming the input audio to just the padded activity window
    # removes that ambiguous stretch entirely; every resulting timestamp
    # then has the window's start time added back on so it lines up with
    # the original (untrimmed) track. Skipped automatically (falls back to
    # the original untrimmed behavior) if no window was detected, if the
    # window barely trims anything, or if the trim itself fails for any
    # reason -- this must never be able to break alignment outright.
    align_input_path = vocals_path
    window_offset = 0.0
    if vocal_window is not None:
        onset, offset = vocal_window
        try:
            full_duration = get_audio_duration(vocals_path)
        except Exception:
            full_duration = None
        MIN_TRIM_SEC = 3.0
        trims_enough = (
            onset >= MIN_TRIM_SEC
            or (full_duration is not None and (full_duration - offset) >= MIN_TRIM_SEC)
        )
        if trims_enough:
            trim_dir = out_dir if out_dir is not None else vocals_path.parent
            windowed_path = trim_dir / "vocals_for_alignment_windowed.wav"
            dur_str = f"{full_duration:.2f}s" if full_duration is not None else "unknown"
            print(f"  Detected vocal activity window [{onset:.2f}s - {offset:.2f}s] from raw audio "
                  f"(full track: {dur_str}); trimming forced-alignment input to this window to keep "
                  f"the aligner from drifting across the surrounding silence/instrumental...")
            cmd = ["ffmpeg", "-y", "-i", str(vocals_path), "-ss", str(onset)]
            if full_duration is None or offset < full_duration:
                cmd += ["-to", str(offset)]
            cmd += ["-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", str(windowed_path)]
            try:
                run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if windowed_path.exists() and windowed_path.stat().st_size > 0:
                    align_input_path = windowed_path
                    window_offset = onset
                else:
                    print("  Windowed trim produced no output; falling back to the full audio for alignment.")
            except Exception as e:
                print(f"  Failed to trim audio to the detected window ({e}); "
                      f"falling back to the full audio for alignment.")
        else:
            print(f"  Detected vocal window [{onset:.2f}s - {offset:.2f}s] is close to the full track "
                  f"length; skipping windowing (not enough to gain from trimming).")

    print("  Loading forced-alignment model (one-time ~1.2GB download on first run)...")
    try:
        alignment_model, alignment_tokenizer = load_alignment_model(device, dtype=torch.float32)
    except Exception as e:
        print(f"  Could not load on {device} ({e}); falling back to CPU.")
        alignment_model, alignment_tokenizer = load_alignment_model("cpu", dtype=torch.float32)

    audio_waveform = load_audio(str(align_input_path), alignment_model.dtype, alignment_model.device)

    emissions, stride = generate_emissions(alignment_model, audio_waveform, batch_size=8)
    tokens_starred, text_starred = preprocess_text(full_text, romanize=True, language=language)
    segments, scores, blank_token = get_alignments(emissions, tokens_starred, alignment_tokenizer)
    spans = get_spans(tokens_starred, segments, blank_token)
    word_results = postprocess_results(text_starred, spans, stride, scores)

    # Word counts must be computed from the SAME cleaned text that was
    # actually fed to the aligner above (alignment_lyric_lines), not the
    # original lyric_lines_text -- a line where quote-stripping removed an
    # entire orphaned quote "word" (e.g. `"Relax, " said...`) now has one
    # fewer token in the aligned stream than a naive count of the original
    # text would expect, and per-line counts must match reality or lines
    # slice against the wrong word boundaries downstream.
    per_line_counts = [len(lt.split()) for lt in alignment_lyric_lines]
    expected_total = sum(per_line_counts)
    if len(word_results) != expected_total:
        raise ValueError(
            f"Word-count mismatch after alignment: got {len(word_results)} word results but "
            f"expected {expected_total}. Stopping instead of guessing how to slice lines."
        )

    lines_out = []
    wi = 0
    for line_text, n in zip(lyric_lines_text, per_line_counts):
        word_entries = word_results[wi:wi + n]
        wi += n
        if not word_entries:
            continue
        words = [
            {"text": we["text"], "start": round(we["start"] + window_offset, 3),
             "end": round(we["end"] + window_offset, 3),
             "score": we.get("score", 0.0)}
            for we in word_entries
        ]
        line_score = sum(w["score"] for w in words) / len(words)
        lines_out.append({
            "start": words[0]["start"], "end": words[-1]["end"], "words": words,
            "score": line_score, "text": line_text, "is_adlib": is_adlib_line(line_text),
        })

    flag_low_confidence_lines(lines_out)
    return lines_out


def flag_low_confidence_lines(lines_out, z_threshold=1.5):
    scores = [l["score"] for l in lines_out if "score" in l]
    if len(scores) < 3:
        return
    mean = sum(scores) / len(scores)
    variance = sum((s - mean) ** 2 for s in scores) / len(scores)
    std = variance ** 0.5
    if std < 1e-6:
        return
    flagged = [(i, l) for i, l in enumerate(lines_out) if (mean - l["score"]) / std >= z_threshold]
    if flagged:
        print(f"\n  WARNING: {len(flagged)} line(s) have unusually low alignment confidence:")
        for i, l in flagged:
            txt = " ".join(w["text"] for w in l["words"])
            print(f"    Line {i+1} [{l['start']:.2f}-{l['end']:.2f}] (score {l['score']:.2f}): {txt}")


def cap_anomalous_word_durations(lines, factor=4.0):
    """Fixes a real bug found on a duet test: a wordless passage (chorus
    hum, ad-lib, instrumental break) with no corresponding entry in the
    lyrics text has nothing for the aligner to attach it to, so the CTC
    aligner sometimes absorbs that extra time into the boundary of the
    nearest real word instead -- usually stretching the LAST word before
    the gap far beyond how long it's actually sung, which visually shows
    up as that word's color-fill crawling in slow motion until the hum
    ends.

    This is a generic, general-purpose safeguard (not specific to any one
    song): any word whose measured duration is more than `factor`x the
    song's own median word duration is treated as having absorbed a gap
    it shouldn't have, and is capped back down to a reasonable length. The
    line's overall end time is recomputed from the (now-capped) last word,
    so the display simply holds on the finished line -- exactly like any
    other ordinary instrumental gap -- instead of stretching the sweep.

    This is a safety net, not a substitute for good input: the cleanest
    fix for a real hum/ad-lib section is adding a placeholder line for it
    in your lyrics text (e.g. "(humming)"), the same way ad-libs like
    "(excuse me)" were handled for the very first song -- that gives the
    aligner something real to anchor to instead of guessing. Flagged
    words are printed either way so you can decide.
    """
    durations = [w["end"] - w["start"] for l in lines for w in l["words"]]
    if len(durations) < 10:
        return
    durations_sorted = sorted(durations)
    n = len(durations_sorted)
    median_dur = durations_sorted[n // 2] if n % 2 else (durations_sorted[n // 2 - 1] + durations_sorted[n // 2]) / 2
    if median_dur <= 0:
        return
    cap = median_dur * factor

    flagged = []
    for l in lines:
        for w in l["words"]:
            dur = w["end"] - w["start"]
            if dur > cap:
                flagged.append((l, dict(w), dur))
                w["end"] = w["start"] + cap
        if l["words"]:
            l["end"] = l["words"][-1]["end"]

    if flagged:
        print(f"\n  WARNING: {len(flagged)} word(s) had anomalously long durations (>{factor:.0f}x the "
              f"song's median word length, ~{median_dur:.2f}s) -- likely a hum/ad-lib/instrumental "
              f"passage with no matching lyrics text got absorbed into that word's timing. Capped to "
              f"{cap:.2f}s for display; for a cleaner fix, add a placeholder line for that passage to "
              f"your lyrics file at the right spot (see this function's docstring):")
        for l, w, dur in flagged:
            print(f"    '{w['text']}' at {w['start']:.2f}s in line \"{l['text']}\" measured {dur:.2f}s")


def flag_slow_lines(lines, factor=0.3):
    """Detection-only safety net (prints a console warning, changes no
    timings -- safe for unattended runs): flags any line whose singing pace
    (words per second, using the line's own start/end and word count) is far
    slower than the song's typical pace.

    This catches a real bug pattern found on a duet test: a wordless chorus
    passage got almost entirely absorbed into a short nearby real line (a
    4-word line stretched to over 20 seconds), while a single-word
    placeholder like "(Chorus)" -- meant to anchor that passage -- got
    squeezed down to under a second instead. Root cause: forced alignment
    matches each letter to wherever the acoustic model finds the strongest
    signal for that letter's *sound*. A hum/mutter passage is almost all
    vowel/nasal sound with very little hard-consonant content, so a
    consonant-heavy placeholder word (like "chorus" itself) can find almost
    no acoustic support anywhere in it and gets starved out in favor of
    neighboring real words, even though those real words don't actually
    match the hum either -- they're just relatively less bad. This is
    cap_anomalous_word_durations()'s blind spot: that function catches one
    WORD's own duration ballooning, but here the whole LINE is short (its
    total word count is normal) while its total time span is what's
    absurd -- a different shape of the same underlying problem.

    This function only reports; it does not resize or move anything. If you
    hit this, the fix is on the lyrics-text side: replace a single
    descriptive placeholder with several short, repeated, vowel-heavy
    syllables that actually resemble the hum/mutter sound (e.g. several
    lines of "(Aa Aa Aa Aa)" rather than one "(Chorus)"), sized roughly to
    the passage's real duration -- vowel-heavy text gives the aligner much
    more evenly-distributed acoustic matches to lock onto instead of one
    word the model has no real signal for.
    """
    rates = []
    for l in lines:
        dur = l["end"] - l["start"]
        n = len(l["words"])
        if dur > 0 and n > 0:
            rates.append(n / dur)
    if len(rates) < 5:
        return
    rates_sorted = sorted(rates)
    m = len(rates_sorted)
    median_rate = rates_sorted[m // 2] if m % 2 else (rates_sorted[m // 2 - 1] + rates_sorted[m // 2]) / 2
    if median_rate <= 0:
        return
    threshold = median_rate * factor

    flagged = []
    for l in lines:
        dur = l["end"] - l["start"]
        n = len(l["words"])
        if dur <= 0 or n == 0:
            continue
        rate = n / dur
        if rate < threshold:
            flagged.append((l, rate))

    if flagged:
        print(f"\n  WARNING: {len(flagged)} line(s) are sung far slower than the song's typical pace "
              f"(~{median_rate:.2f} words/sec) -- likely absorbed a nearby wordless passage (chorus hum, "
              f"ad-lib) into this line's word timings, the same root cause as the anomalous-word-duration "
              f"check above but showing up as a whole slow LINE instead of one stretched word:")
        for l, rate in flagged:
            print(f"    [{l['start']:.2f}-{l['end']:.2f}] ({rate:.2f} words/sec vs ~{median_rate:.2f} "
                  f"typical) \"{l['text']}\" -- if there's an un-transcribed hum/chorus near this "
                  f"timestamp, see this function's docstring for how to placeholder it more effectively.")


# ============================================================================
# Step 3b: Two-voice (duet) pitch classification -- now opt-in
# ============================================================================

def classify_voices(vocals_path, lines):
    """Assign each line to 'MALE' (lower pitch register) or 'FEMALE'
    (higher register) based on the vocal audio during that line's time
    span. This is a heuristic, not real speaker ID -- there's no signal in
    this pipeline that distinguishes "a different person" from "the same
    person on a different note," so it only makes sense for genuine duets
    with two clearly separated vocal ranges. Do not enable for solo songs
    (a single singer's own melodic range would get split by note instead,
    which is misleading).

    2-cluster k-means (1D, on semitones) on each line's median F0 --
    lower cluster is labeled MALE, higher FEMALE (a labeling convention,
    not a guarantee; swap Config.VOICE_COLORS' "MALE"/"FEMALE" keys if your
    song's actual singers are the other way around). Every line gets
    assigned to its nearer cluster, no in-between category.

    (A third "BOTH" category for lines sung together was tried and removed
    -- on a real duet test it mislabeled genuine male/female lines, since
    there's no reliable audio signal for "two voices at once" available
    here. Lines close to the midpoint between the two clusters are still
    printed as a borderline note, in case you want to spot-check them, but
    they're assigned to a side rather than a third color.)
    """
    import librosa

    print("  Classifying voices by pitch (for duet color separation)...")
    y, sr = librosa.load(str(vocals_path), sr=22050, mono=True)

    f0, voiced_flag, _ = librosa.pyin(
        y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"), sr=sr, frame_length=2048
    )
    times = librosa.times_like(f0, sr=sr)

    def median_f0_semitones(t0, t1):
        mask = (times >= t0) & (times <= t1) & voiced_flag & ~np.isnan(f0)
        vals = f0[mask]
        if len(vals) < 3:
            return None
        med_hz = float(np.median(vals))
        return 12 * np.log2(med_hz / 440.0)

    line_semis = [median_f0_semitones(l["start"], l["end"]) for l in lines]
    valid = [(i, s) for i, s in enumerate(line_semis) if s is not None]
    if len(valid) < 4:
        print("  Not enough voiced lines to classify -- defaulting all lines to MALE.")
        for l in lines:
            l["voice"] = "MALE"
        return None

    semis = np.array([s for _, s in valid])
    c0, c1 = np.percentile(semis, 20), np.percentile(semis, 80)
    for _ in range(50):
        d0, d1 = np.abs(semis - c0), np.abs(semis - c1)
        assign = (d1 < d0).astype(int)
        new_c0 = semis[assign == 0].mean() if np.any(assign == 0) else c0
        new_c1 = semis[assign == 1].mean() if np.any(assign == 1) else c1
        if abs(new_c0 - c0) < 1e-4 and abs(new_c1 - c1) < 1e-4:
            c0, c1 = new_c0, new_c1
            break
        c0, c1 = new_c0, new_c1
    if c0 > c1:
        c0, c1 = c1, c0

    midpoint = (c0 + c1) / 2
    borderline_margin = Config.VOICE_BORDERLINE_MARGIN_SEMITONES

    for l in lines:
        l["voice"] = "MALE"

    borderline = []
    for i, semi in valid:
        lines[i]["voice"] = "MALE" if semi < midpoint else "FEMALE"
        if abs(semi - midpoint) <= borderline_margin:
            borderline.append(i)

    hz0, hz1 = 440.0 * 2 ** (c0 / 12), 440.0 * 2 ** (c1 / 12)
    print(f"  Voice clusters: MALE ~{hz0:.0f}Hz (lower), FEMALE ~{hz1:.0f}Hz (higher)")
    if borderline:
        print(f"  {len(borderline)} line(s) had pitch close to the midpoint between the two voices -- "
              f"assigned to the nearer one, but worth a spot-check:")
        for i in borderline:
            txt = " ".join(w["text"] for w in lines[i]["words"])
            print(f"    [{lines[i]['start']:.2f}-{lines[i]['end']:.2f}] ({lines[i]['voice']}) {txt}")

    return {"MALE_hz": hz0, "FEMALE_hz": hz1}


def read_voice_overrides(path):
    """Parses a voice-override file: either a raw copy of a previous run's
    line_timing_preview.txt with the [MALE]/[FEMALE] tags hand-corrected, or
    any file matching that same per-line format. Returns an ordered list of
    (voice, text) tuples -- text is kept only for a sanity-check against the
    current run's lines, not used for timing (this does NOT replace forced
    alignment; it only overrides the voice classification, since pitch-based
    voice detection is a heuristic that a human can usually correct faster
    and more reliably than the code can, especially on songs with more than
    two singers).

    Why this exists: pitch-only classification can only ever split "higher"
    from "lower," never tell apart two different people -- it's reliably
    right on some phrases and reliably wrong on others (a singer's own
    higher notes crossing into the other cluster), verified concretely on a
    real 25-line file. Rather than chase that with more pitch heuristics, a
    human spot-check of the auto-generated line_timing_preview.txt is fast
    and fully reliable, and this just wires that correction back in.
    """
    row_re = re.compile(r"^\s*\[\s*(-?[\d.]+)\s*-\s*(-?[\d.]+)\]\s*\[([A-Za-z]+)\]\s*(.*)$")
    overrides = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            raw = raw.rstrip("\n")
            if not raw.strip():
                continue
            m = row_re.match(raw)
            if not m:
                raise ValueError(
                    f"Voice-override file line doesn't match the expected "
                    f"'[start - end] [VOICE] text' format: {raw!r}\n"
                    f"This should be a copy of line_timing_preview.txt (hand-edited "
                    f"voice tags only) from a previous run on this same song."
                )
            voice = m.group(3).strip().upper()
            text = m.group(4).strip()
            overrides.append((voice, text))
    return overrides


def _normalize_for_compare(text):
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def apply_voice_overrides(lines, overrides):
    """Overrides lines[i]['voice'] from a hand-corrected voice-override file,
    matched strictly by line ORDER (index) -- not by fuzzy text matching,
    since silently applying a correction to the wrong line would be worse
    than the bug this is fixing. Hard-fails on a line-count mismatch (most
    likely cause: the override file is from a different song/lyrics-file
    version than this run). Line text is still compared as a softer sanity
    check -- a mismatch there doesn't stop the run, but is printed loudly so
    you can confirm before trusting the render, since minor punctuation/
    transliteration differences between runs are expected and harmless.
    """
    if len(overrides) != len(lines):
        raise ValueError(
            f"Voice-override file has {len(overrides)} line(s) but this run produced "
            f"{len(lines)} line(s) -- refusing to apply overrides by position, since a "
            f"count mismatch means they'd land on the wrong lines. Make sure the override "
            f"file was generated from THIS song with THIS lyrics file (i.e. it's a "
            f"line_timing_preview.txt from a previous run on the exact same input)."
        )

    text_mismatches = []
    changed = 0
    for i, (line, (voice, override_text)) in enumerate(zip(lines, overrides)):
        current_text = line.get("text", " ".join(w["text"] for w in line["words"]))
        if _normalize_for_compare(current_text) != _normalize_for_compare(override_text):
            text_mismatches.append((i, current_text, override_text))
        if line.get("voice") != voice:
            changed += 1
        line["voice"] = voice

    print(f"  Applied voice overrides: {changed}/{len(lines)} line(s) changed from the "
          f"auto-classifier's guess.")
    if text_mismatches:
        print(f"  NOTE: {len(text_mismatches)} line(s)' text didn't exactly match between "
              f"this run and the override file (voice was still applied by position -- "
              f"spot-check these):")
        for i, cur, ov in text_mismatches:
            print(f"    line {i + 1}: this run says \"{cur}\" / override file says \"{ov}\"")


# ============================================================================
# Step 3c: Whisper-fallback timing helpers (unchanged from v2)
# ============================================================================

def split_proportional(start, end, weights):
    total_w = sum(weights) or 1
    dur = end - start
    t = start
    out = []
    for w in weights:
        seg_dur = dur * (w / total_w)
        out.append((t, t + seg_dur))
        t += seg_dur
    return out


def merge_blocks_to_target_count(blocks, target_count):
    blocks = [tuple(b) for b in blocks]
    while len(blocks) > target_count and len(blocks) > 1:
        gaps = [blocks[i + 1][0] - blocks[i][1] for i in range(len(blocks) - 1)]
        merge_at = min(range(len(gaps)), key=lambda i: gaps[i])
        merged = (blocks[merge_at][0], blocks[merge_at + 1][1])
        blocks = blocks[:merge_at] + [merged] + blocks[merge_at + 2:]
    return blocks


def allocate_lines_to_blocks(lyric_lines, blocks):
    n_lines = len(lyric_lines)
    block_durs = [b[1] - b[0] for b in blocks]
    total_dur = sum(block_durs) or 1

    ideal = [n_lines * (d / total_dur) for d in block_durs]
    floor_alloc = [int(np.floor(x)) for x in ideal]
    remainder = n_lines - sum(floor_alloc)

    order = sorted(range(len(blocks)), key=lambda i: (ideal[i] - floor_alloc[i]), reverse=True)
    alloc = floor_alloc[:]
    i = 0
    while remainder > 0 and order:
        alloc[order[i % len(order)]] += 1
        remainder -= 1
        i += 1

    result_lines = []
    idx = 0
    for bi, count in enumerate(alloc):
        if count == 0:
            continue
        assigned_text_lines = lyric_lines[idx:idx + count]
        idx += count
        b_start, b_end = blocks[bi]
        line_weights = [max(len(t), 1) for t in assigned_text_lines]
        line_spans = split_proportional(b_start, b_end, line_weights)
        for text, (lstart, lend) in zip(assigned_text_lines, line_spans):
            words_text = text.split(" ")
            word_weights = [max(len(w), 1) for w in words_text]
            word_spans = split_proportional(lstart, lend, word_weights)
            words = [
                {"text": wt, "start": round(ws, 3), "end": round(we, 3)}
                for wt, (ws, we) in zip(words_text, word_spans)
            ]
            result_lines.append({
                "start": round(lstart, 3), "end": round(lend, 3), "words": words, "text": text,
                "is_adlib": is_adlib_line(text),
            })
    return result_lines


def run_whisper(vocals_path, device, model_size=None, temperature=None):
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import whisper

    size = model_size if model_size is not None else Config.WHISPER_MODEL_SIZE

    def _load_and_transcribe(dev):
        print(f"  Loading Whisper model '{size}' on {dev}...")
        model = whisper.load_model(size, device=dev)
        kwargs = dict(
            word_timestamps=True, verbose=False, language=Config.WHISPER_LANGUAGE,
        )
        # temperature stays unset (Whisper's own default temperature-fallback
        # tuple) for every existing caller -- only passed explicitly by
        # callers that need deterministic single-pass decoding (see
        # detect_vocal_window()). Whisper's default fallback (retrying at
        # higher, randomly-sampled temperatures when its own quality checks
        # fail) is valuable for real transcription accuracy and must not be
        # disabled pipeline-wide.
        if temperature is not None:
            kwargs["temperature"] = temperature
        return model.transcribe(str(vocals_path), **kwargs)

    try:
        return _load_and_transcribe(device)
    except Exception as e:
        msg = str(e)
        retriable = (
            device != "cpu" and (
                "float64" in msg or "MPS" in msg or "CERTIFICATE_VERIFY_FAILED" in msg
            )
        )
        if retriable:
            reason = (
                "Whisper's word-timestamp alignment doesn't support Apple's MPS backend"
                if "float64" in msg or "MPS" in msg else "a certificate error occurred"
            )
            print(f"  {device} failed ({reason}); retrying on CPU instead...")
            return _load_and_transcribe("cpu")
        raise


def _is_likely_hallucination(seg):
    """A raw Whisper segment is treated as likely instrumental hallucination
    only when BOTH avg_logprob is very low AND no_speech_prob is very high
    -- see Config.MIN_AVG_LOGPROB / Config.MAX_NO_SPEECH_PROB_FOR_DROP's
    docstring for why avg_logprob alone isn't a reliable enough signal on
    its own (a real, quietly-sung vocal entrance right after a long
    instrumental passage can legitimately score a low avg_logprob while
    still being real singing)."""
    return (
        seg.get("avg_logprob", 0) < Config.MIN_AVG_LOGPROB
        and seg.get("no_speech_prob", 0) >= Config.MAX_NO_SPEECH_PROB_FOR_DROP
    )


def clean_whisper_segments(whisper_result):
    kept = [seg for seg in whisper_result["segments"] if not _is_likely_hallucination(seg)]
    if not kept:
        return []

    merged = [{"start": kept[0]["start"], "end": kept[0]["end"], "segments": [kept[0]]}]
    for seg in kept[1:]:
        if seg["start"] - merged[-1]["end"] < Config.MERGE_SEGMENT_GAP:
            merged[-1]["end"] = seg["end"]
            merged[-1]["segments"].append(seg)
        else:
            merged.append({"start": seg["start"], "end": seg["end"], "segments": [seg]})
    return merged


def segments_as_blocks(whisper_result):
    cleaned = clean_whisper_segments(whisper_result)
    dropped_segs = [seg for seg in whisper_result["segments"] if _is_likely_hallucination(seg)]
    if dropped_segs:
        print(f"  Filtered out {len(dropped_segs)} low-confidence segment(s) (likely instrumental hallucination):")
        for seg in dropped_segs:
            print(f"    [{seg['start']:7.2f} - {seg['end']:7.2f}]  "
                  f"avg_logprob={seg.get('avg_logprob', 0):.2f}  "
                  f"no_speech_prob={seg.get('no_speech_prob', 0):.2f}  "
                  f"text={seg.get('text', '').strip()!r}")
    return [(c["start"], c["end"]) for c in cleaned]


def detect_vocal_window(raw_audio_path, pad_before=2.0, pad_after=2.0):
    """Runs a fast, cheap Whisper pass on the RAW (pre-vocal-separation)
    audio purely to find a rough "where is there likely vocal activity"
    window -- NOT for word-level transcription accuracy, that's what
    forced-alignment against the user's own lyrics text is for.

    Why raw audio, deliberately, and why this is safe here specifically:
    a real singing voice mixed with instruments is often still detectable
    as speech-like sound to Whisper even when it's too quiet/blended for
    a full transcription to come out clean or correct -- confirmed
    directly on a real song with a long instrumental intro, where the
    same passage, AFTER vocal separation, produced garbled/wrong text,
    but transcribed correctly on the raw mixed audio. Using raw audio for
    full-song transcription accuracy would be a bad trade (background
    instruments generally hurt Whisper's word-level accuracy across a
    whole song, which is why vocal separation is used for that job) --
    but finding a coarse activity window is a much lower bar, and this
    function is ONLY ever used for that, never for word text.

    Reuses the existing run_whisper() + segments_as_blocks() low-
    confidence filtering (Config.MIN_AVG_LOGPROB / MAX_NO_SPEECH_PROB_
    FOR_DROP) rather than a new detector, so a hallucinated segment
    during a loud instrumental doesn't get mistaken for the vocal start.
    Uses the fast 'base' Whisper model on CPU -- this is a coarse
    boundary check, not the final transcript, so the extra accuracy (and
    much longer runtime) of the pipeline's normal 'medium' model isn't
    needed here.

    Returns (onset, offset) in seconds -- the first and last detected
    activity block's timestamps, padded outward by pad_before/pad_after
    (clamped to [0, audio duration]) so the forced-aligner still gets a
    little headroom rather than a razor-exact cut. Returns None if no
    vocal activity was detected at all, or if anything about this
    detection step fails -- callers should treat None as "skip windowing
    entirely, run forced-alignment against the full audio as before,"
    never as license to guess a window.
    """
    try:
        # temperature=0.0 forces single-pass, deterministic decoding for
        # this coarse pass. This matters specifically here: on a raw,
        # unseparated mix with a long instrumental stretch before the
        # vocals start, Whisper's own default temperature-fallback (which
        # retries at randomly-sampled higher temperatures when its
        # confidence checks fail) was observed, directly in testing, to
        # make the RESULT NON-DETERMINISTIC run-to-run on identical audio
        # -- occasionally hallucinating a "detected activity" block during
        # pure instrumental. Fixing temperature at 0.0 eliminated that
        # instability in the same test. This only affects this detection
        # call -- run_whisper()'s default behavior (used everywhere else,
        # including the real transcription passes) is unchanged.
        whisper_result = run_whisper(raw_audio_path, "cpu", model_size="base", temperature=0.0)

        # Even with deterministic decoding, Whisper still reliably labels
        # purely-instrumental stretches with filler captions like "Music"
        # or musical-note symbols -- confirmed directly in testing (e.g.
        # confident, non-hallucination-flagged segments transcribed as
        # just " Music" during a guitar-only intro). These pass the
        # existing avg_logprob/no_speech_prob hallucination filter (they
        # ARE what Whisper "confidently" heard), so they need a second,
        # content-based filter specific to this coarse-detection use --
        # not applied to clean_whisper_segments()/segments_as_blocks()
        # themselves, so real transcription elsewhere in the pipeline is
        # unaffected.
        real_segments = [
            seg for seg in whisper_result["segments"]
            if not _is_nonlyric_filler_text(seg.get("text", ""))
        ]
        filtered_result = {**whisper_result, "segments": real_segments}

        blocks = segments_as_blocks(filtered_result)
        if not blocks:
            return None
        duration = get_audio_duration(raw_audio_path)
        onset = max(0.0, blocks[0][0] - pad_before)
        offset = min(duration, blocks[-1][1] + pad_after)
        if offset <= onset:
            return None
        return onset, offset
    except Exception as e:
        print(f"  Vocal-activity detection for alignment windowing failed ({e}); "
              f"skipping windowing -- forced alignment will run against the full audio.")
        return None


def _is_nonlyric_filler_text(text):
    """True for Whisper segment text that is a filler/instrumental caption
    rather than actual sung words -- e.g. "Music", "[Music]", "♪", "🎶",
    or text that's empty once punctuation/symbols are stripped. Whisper
    frequently (and confidently -- these pass the avg_logprob/
    no_speech_prob hallucination filter) captions purely-instrumental
    stretches this way. Used only by detect_vocal_window()'s coarse
    activity scan, never for real transcription."""
    import re
    stripped = re.sub(r"[^\w]", "", text.strip().lower())
    if not stripped:
        return True
    return stripped in {"music", "instrumental", "instrumentalmusic"}


def build_lines_from_whisper_text(whisper_result):
    def maybe_transliterate(text):
        if Config.TRANSLITERATE_NON_LATIN and any(ord(c) > 127 for c in text):
            from unidecode import unidecode
            return unidecode(text).strip()
        return text.strip()

    cleaned = clean_whisper_segments(whisper_result)
    lines = []
    for block in cleaned:
        for seg in block["segments"]:
            words = []
            for w in seg.get("words", []):
                text = maybe_transliterate(w["word"])
                if text:
                    words.append({"text": text, "start": w["start"], "end": w["end"]})
            if words:
                line_text = " ".join(w["text"] for w in words)
                lines.append({
                    "start": words[0]["start"], "end": words[-1]["end"], "words": words,
                    "text": line_text, "is_adlib": is_adlib_line(line_text),
                })
    return lines


def split_long_lines(lines, max_width_fraction=None):
    """Splits any line whose rendered text would be wider than the lyrics
    panel into two or more shorter lines, so words never get silently
    clipped off the panel's left/right edge at render time.

    Why this is needed: draw_line() (in render_video, below) draws a
    line's full joined text as one un-wrapped string centered in a
    fixed-size panel image -- it never wraps or shrinks to fit. Anything
    drawn outside the panel image's own pixel bounds is just dropped by
    PIL, no error, no visual cue. Real-world case this was built from: a
    Whisper segment (no lyrics file provided) spanning several sentences
    with no natural pause-driven break came out ~1620px wide against a
    1450px panel, silently losing the first letter of "shimmering" and
    the last two letters of "the" off the two edges.

    Split points are chosen at a punctuation mark (comma, period,
    semicolon, colon, question mark, exclamation mark) as close to the
    middle of the line as possible -- the natural place for a lyrics/
    subtitle line break. If a line has no punctuation at all, it's split
    at the midpoint by word count instead so it still fits, at the cost of
    a slightly less natural break point. Recurses on each half, so a line
    spanning 3+ sentences ends up fully within width after multiple
    splits, not just cut once. A single word that alone is still wider
    than the panel can't be split further and is left as-is (this should
    be extremely rare).

    Runs against the exact same font/size render_video() renders with, so
    the fit check matches what will actually appear on screen rather than
    approximating it.

    Any key already on a line dict besides words/start/end/text/is_adlib
    (e.g. "voice", once voice classification has run) is carried over
    unchanged to every piece a line gets split into -- deliberately, so
    this can also be called safely after voice classification without
    losing per-line voice tags. (In this pipeline's actual call order it
    runs BEFORE voice classification/overrides, so every downstream
    per-line step -- word-duration capping, slow-line flagging, voice
    classification, voice overrides, the printed/saved timing preview --
    already sees the final, post-split lines, matching what's rendered.)
    """
    from PIL import Image, ImageDraw
    font = load_font(Config.FONT_CANDIDATES_BOLD, Config.LYRIC_FONT_SIZE)
    dummy_draw = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    fraction = max_width_fraction if max_width_fraction is not None else Config.MAX_LINE_WIDTH_FRACTION
    max_width_px = Config.PANEL_W * fraction

    PUNCT_SPLIT_CHARS = {",", ".", "!", "?", ";", ":"}

    def text_width(words):
        txt = " ".join(w["text"] for w in words)
        bbox = dummy_draw.textbbox((0, 0), txt, font=font)
        return bbox[2] - bbox[0]

    def make_line(words, template):
        text = " ".join(w["text"] for w in words)
        new_line = {k: v for k, v in template.items()
                    if k not in ("words", "start", "end", "text", "is_adlib")}
        new_line.update({
            "words": words,
            "start": words[0]["start"],
            "end": words[-1]["end"],
            "text": text,
            "is_adlib": is_adlib_line(text),
        })
        return new_line

    def split_one(line):
        words = line["words"]
        if len(words) <= 1 or text_width(words) <= max_width_px:
            return [line]

        candidates = [
            i for i, w in enumerate(words[:-1])
            if w["text"] and w["text"][-1] in PUNCT_SPLIT_CHARS
        ]
        if candidates:
            mid = len(words) / 2
            split_i = min(candidates, key=lambda i: abs((i + 1) - mid))
        else:
            split_i = max(0, len(words) // 2 - 1)

        left_words, right_words = words[:split_i + 1], words[split_i + 1:]
        if not left_words or not right_words:
            return [line]  # guard only -- the index math above can't actually hit this

        return split_one(make_line(left_words, line)) + split_one(make_line(right_words, line))

    result = []
    lines_split = 0
    for line in lines:
        pieces = split_one(line)
        if len(pieces) > 1:
            lines_split += 1
        result.extend(pieces)

    if lines_split:
        print(f"  Split {lines_split} line(s) too wide for the display panel into "
              f"{len(result)} total line(s) (was {len(lines)}).")
    return result


# ============================================================================
# Step 4: Render
# ============================================================================

def get_audio_duration(wav_path):
    with contextlib.closing(wave.open(str(wav_path), "r")) as wf:
        return wf.getnframes() / float(wf.getframerate())


def load_font(candidates, size):
    from PIL import ImageFont
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    print(f"  WARNING: no candidate font found, using PIL default (size will be fixed).")
    from PIL import ImageFont
    return ImageFont.load_default()


def build_backgrounds(image_paths):
    from PIL import Image
    bases = []
    for p in image_paths:
        img = Image.open(p).convert("RGB")
        scale = Config.OUT_H / img.height
        new_w = int(img.width * scale)
        resized = img.resize((new_w, Config.OUT_H), Image.LANCZOS)
        canvas = Image.new("RGB", (Config.OUT_W, Config.OUT_H), (0, 0, 0))
        x_off = (Config.OUT_W - new_w) // 2
        canvas.paste(resized, (x_off, 0))
        bases.append(canvas.convert("RGBA"))
    return bases


def build_ticker_text(song_title, film_name, artist_name):
    parts = []
    if song_title:
        parts.append(song_title)
    meta_bits = [b for b in (film_name, artist_name) if b]
    if meta_bits:
        parts.append(" / ".join(meta_bits))
    song_info = "  •  ".join(parts)
    if song_info:
        return f"{song_info}     •     {Config.TICKER_TEXT}"
    return Config.TICKER_TEXT


def render_video(lines, vocal_blocks, duration, instrumental_path, out_dir, ticker_text,
                  output_filename="karaoke_final.mp4"):
    from PIL import Image, ImageDraw

    lyric_font = load_font(Config.FONT_CANDIDATES_BOLD, Config.LYRIC_FONT_SIZE)
    ticker_font = load_font(Config.FONT_CANDIDATES_REGULAR, Config.TICKER_FONT_SIZE)
    countdown_font = load_font(Config.FONT_CANDIDATES_BOLD, Config.COUNTDOWN_FONT_SIZE)

    backgrounds = build_backgrounds(Config.BACKGROUND_IMAGES)

    PANEL_CX = Config.OUT_W // 2
    PANEL_CY = Config.PANEL_CENTER_Y
    PANEL_W, PANEL_H = Config.PANEL_W, Config.PANEL_H
    N_VIS = Config.VISIBLE_LINES
    SLOT = Config.LINE_SLOT_HEIGHT

    panel_top = PANEL_CY - PANEL_H // 2
    bar_y1 = panel_top - Config.PROGRESS_BAR_MARGIN_ABOVE_PANEL
    bar_y0 = bar_y1 - Config.PROGRESS_BAR_HEIGHT
    bar_x0 = PANEL_CX - PANEL_W // 2
    bar_x1 = PANEL_CX + PANEL_W // 2

    badge_r = Config.COUNTDOWN_BADGE_SIZE // 2
    badge_cy = bar_y0 - Config.COUNTDOWN_MARGIN_ABOVE_PANEL - badge_r
    badge_cx = PANEL_CX

    # row vertical centers within the panel layer, for N_VIS visible rows
    # plus 1 extra (off the bottom) that slides into view during transitions
    top_margin = (PANEL_H - N_VIS * SLOT) / 2

    def row_center(i):
        return top_margin + i * SLOT + SLOT / 2

    TICKER_Y0, TICKER_Y1 = Config.OUT_H - 90, Config.OUT_H - 43
    dummy = Image.new("RGB", (10, 10))
    ticker_bbox = ImageDraw.Draw(dummy).textbbox((0, 0), ticker_text, font=ticker_font)
    ticker_text_w = ticker_bbox[2] - ticker_bbox[0]

    gaps = []
    if vocal_blocks:
        if vocal_blocks[0][0] > 0:
            gaps.append((0.0, vocal_blocks[0][0]))
        for i in range(len(vocal_blocks) - 1):
            gaps.append((vocal_blocks[i][1], vocal_blocks[i + 1][0]))
    else:
        gaps.append((0.0, duration))

    def countdown_number(t):
        for g_start, g_end in gaps:
            if g_end - g_start >= Config.COUNTDOWN_GAP_THRESHOLD:
                lead_start = g_end - Config.COUNTDOWN_LEAD_SECONDS
                if lead_start <= t < g_end:
                    return max(1, int(np.ceil(g_end - t)))
        return None

    def active_line_index(t):
        for i, l in enumerate(lines):
            if l["start"] <= t <= l["end"]:
                return i
        return None

    def next_line_index(t):
        for i, l in enumerate(lines):
            if l["start"] > t:
                return i
        return None

    def _smoothstep(x):
        x = min(max(x, 0.0), 1.0)
        return x * x * (3 - 2 * x)

    def scroll_center_index(t):
        if not lines:
            return 0.0
        idx = active_line_index(t)
        if idx is not None:
            return float(idx)
        nxt = next_line_index(t)
        if nxt is None:
            return float(len(lines) - 1)
        if nxt == 0:
            return 0.0
        prev_end = lines[nxt - 1]["end"]
        next_start = lines[nxt]["start"]
        transition_start = max(prev_end, next_start - Config.SCROLL_TRANSITION_SECONDS)
        if t < transition_start:
            return float(nxt - 1)
        frac = (t - transition_start) / max(next_start - transition_start, 1e-6)
        return (nxt - 1) + _smoothstep(frac)

    def upcoming_active_colors_for_line(line):
        """Returns (upcoming_color, active_color) for a line. Ad-lib/chorus
        filler lines (Config.ADLIB_COLOR) take priority over everything else
        -- they're never voice- or solo-colored, so they read as filler at a
        glance regardless of ENABLE_VOICE_COLORING. Otherwise: for duets,
        both states are colored by voice (Male=blue, Female=dark pink) so the
        singer knows who's up before the line starts; for solo songs,
        upcoming stays the neutral dim gray."""
        if line.get("is_adlib"):
            return Config.ADLIB_COLOR["UPCOMING"], Config.ADLIB_COLOR["ACTIVE"]
        if not Config.ENABLE_VOICE_COLORING:
            return Config.UPCOMING_COLOR, Config.SOLO_ACTIVE_COLOR
        voice = line.get("voice", "MALE")
        pal = Config.VOICE_COLORS.get(voice, Config.VOICE_COLORS["MALE"])
        return pal["UPCOMING"], pal["ACTIVE"]

    def draw_line(draw, y_center, line, t, font, x_center=None):
        if x_center is None:
            x_center = PANEL_CX
        upcoming_color, active_color = upcoming_active_colors_for_line(line)
        sung_color = Config.ADLIB_COLOR["SUNG"] if line.get("is_adlib") else Config.SUNG_COLOR
        txt = " ".join(w["text"] for w in line["words"])
        bbox = draw.textbbox((0, 0), txt, font=font)
        total_w = bbox[2] - bbox[0]
        x = x_center - total_w / 2
        y = y_center - (bbox[3] - bbox[1]) / 2
        for w in line["words"]:
            word_txt = w["text"] + " "
            if t < w["start"]:
                color = upcoming_color
            elif t <= w["end"]:
                color = active_color
            else:
                color = sung_color
            draw.text((x, y), word_txt, font=font, fill=color)
            wbbox = draw.textbbox((0, 0), word_txt, font=font)
            x += (wbbox[2] - wbbox[0])

    def draw_centered(draw, y_center, text, font, color, x_center=None):
        if x_center is None:
            x_center = PANEL_CX
        bbox = draw.textbbox((0, 0), text, font=font)
        x = x_center - (bbox[2] - bbox[0]) / 2
        y = y_center - (bbox[3] - bbox[1]) / 2
        draw.text((x, y), text, font=font, fill=color)

    # --- voice legend (fixed caption just below the panel, duets only) ---
    legend_font = load_font(Config.FONT_CANDIDATES_BOLD, Config.LEGEND_FONT_SIZE) if Config.ENABLE_VOICE_COLORING else None
    legend_entries = []
    if Config.ENABLE_VOICE_COLORING:
        legend_entries = [
            (Config.VOICE_LABELS[v], Config.VOICE_COLORS[v]["ACTIVE"]) for v in ("MALE", "FEMALE")
        ]
    legend_y = PANEL_CY + PANEL_H // 2 + Config.LEGEND_MARGIN_BELOW_PANEL

    def draw_legend(draw):
        if not legend_entries:
            return
        dummy_img = Image.new("RGB", (10, 10))
        d = ImageDraw.Draw(dummy_img)
        widths = []
        for text, _ in legend_entries:
            bbox = d.textbbox((0, 0), text, font=legend_font)
            widths.append(bbox[2] - bbox[0])
        total_w = sum(widths) + Config.LEGEND_GAP_PX * (len(legend_entries) - 1)
        x = Config.OUT_W / 2 - total_w / 2
        for (text, color), w in zip(legend_entries, widths):
            draw_centered(draw, legend_y, text, legend_font, color, x_center=x + w / 2)
            x += w + Config.LEGEND_GAP_PX

    def current_bg_index(t):
        if len(backgrounds) <= 1:
            return 0
        block_idx = 0
        for i, b in enumerate(vocal_blocks):
            if b[0] <= t:
                block_idx = i
        return block_idx % len(backgrounds)

    def build_frame(t):
        frame = backgrounds[current_bg_index(t)].copy()
        draw = ImageDraw.Draw(frame, "RGBA")

        if Config.SHOW_PROGRESS_BAR:
            draw.rectangle([bar_x0, bar_y0, bar_x1, bar_y1], fill=Config.PROGRESS_BAR_BG_COLOR)
            frac = min(max(t / duration, 0), 1)
            fill_x1 = bar_x0 + (bar_x1 - bar_x0) * frac
            draw.rectangle([bar_x0, bar_y0, fill_x1, bar_y1], fill=Config.PROGRESS_BAR_FILL_COLOR)

        px0, px1 = PANEL_CX - PANEL_W // 2, PANEL_CX + PANEL_W // 2
        py0, py1 = PANEL_CY - PANEL_H // 2, PANEL_CY + PANEL_H // 2
        draw.rounded_rectangle([px0, py0, px1, py1], radius=24,
                                fill=Config.PANEL_BG_COLOR, outline=Config.PANEL_OUTLINE_COLOR, width=2)

        if lines:
            ci = scroll_center_index(t)
            base = int(np.floor(ci))
            frac = ci - base
            panel_layer = Image.new("RGBA", (PANEL_W, PANEL_H), (0, 0, 0, 0))
            panel_draw = ImageDraw.Draw(panel_layer, "RGBA")
            # N_VIS visible rows + 1 extra row sliding in from the bottom
            # during a transition, so no blank row ever appears mid-scroll
            for i in range(N_VIS + 1):
                li = base + i
                if 0 <= li < len(lines):
                    y = row_center(i) - frac * SLOT
                    draw_line(panel_draw, y, lines[li], t, lyric_font, x_center=PANEL_W // 2)
            frame.alpha_composite(panel_layer, (px0, py0))
            draw = ImageDraw.Draw(frame, "RGBA")

        draw_legend(draw)

        cd = countdown_number(t)
        if cd is not None:
            draw.ellipse(
                [badge_cx - badge_r, badge_cy - badge_r, badge_cx + badge_r, badge_cy + badge_r],
                fill=Config.COUNTDOWN_BADGE_BG_COLOR, outline=Config.COUNTDOWN_BADGE_OUTLINE_COLOR, width=3,
            )
            draw_centered(draw, badge_cy, str(cd), countdown_font, Config.COUNTDOWN_COLOR)

        if Config.SHOW_TICKER:
            draw.rectangle([0, TICKER_Y0, Config.OUT_W, TICKER_Y1], fill=(5, 5, 8, 175))
            scroll_x = Config.OUT_W - (t * Config.TICKER_SPEED_PX_PER_SEC) % (ticker_text_w + Config.OUT_W)
            ty = TICKER_Y0 + (TICKER_Y1 - TICKER_Y0) // 2 - 14
            draw.text((scroll_x, ty), ticker_text, font=ticker_font, fill=(230, 190, 110, 255))
            draw.text((scroll_x - ticker_text_w, ty), ticker_text, font=ticker_font, fill=(230, 190, 110, 255))

        return frame.convert("RGB")

    n_total_frames = int(duration * Config.FPS)
    video_only = out_dir / "karaoke_video_only.mp4"
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{Config.OUT_W}x{Config.OUT_H}", "-r", str(Config.FPS),
        "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        str(video_only),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    from tqdm import tqdm
    for i in tqdm(range(n_total_frames), desc="Rendering frames"):
        t = i / Config.FPS
        frame = build_frame(t)
        proc.stdin.write(np.array(frame).tobytes())
    proc.stdin.close()
    proc.wait()

    final_out = out_dir / output_filename
    run([
        "ffmpeg", "-y", "-i", str(video_only), "-i", str(instrumental_path),
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(final_out)
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return final_out


def generate_thumbnail(song_title, film_name, artist_name, out_dir, output_filename="thumbnail.png"):
    """1280x720 thumbnail using the same background as-is (no darkened
    band behind the text) -- large title text and smaller film/artist text
    below, each with a dark outline stroke so they stay readable against
    whatever the background looks like at that spot."""
    from PIL import Image, ImageDraw

    title_font = load_font(Config.FONT_CANDIDATES_BOLD, Config.THUMB_TITLE_FONT_SIZE)
    sub_font = load_font(Config.FONT_CANDIDATES_BOLD, Config.THUMB_SUBTITLE_FONT_SIZE)

    bg_path = Config.BACKGROUND_IMAGES[0]
    img = Image.open(bg_path).convert("RGB")
    W, H = Config.THUMB_W, Config.THUMB_H
    scale = max(W / img.width, H / img.height)
    new_size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
    img = img.resize(new_size, Image.LANCZOS)
    x_off = (img.width - W) // 2
    y_off = (img.height - H) // 2
    img = img.crop((x_off, y_off, x_off + W, y_off + H)).convert("RGBA")

    draw = ImageDraw.Draw(img, "RGBA")

    lines = []
    if song_title:
        lines.append((song_title, title_font, Config.THUMB_TITLE_COLOR))
    meta_bits = [b for b in (film_name, artist_name) if b]
    if meta_bits:
        lines.append((" • ".join(meta_bits), sub_font, Config.THUMB_SUBTITLE_COLOR))

    if not lines:
        img.convert("RGB").save(out_dir / output_filename)
        return out_dir / output_filename

    line_gap = 20
    heights = []
    for text, font, _ in lines:
        bbox = draw.textbbox((0, 0), text, font=font)
        heights.append(bbox[3] - bbox[1])
    total_h = sum(heights) + line_gap * (len(lines) - 1)

    y = (H - total_h) // 2
    for (text, font, color), h in zip(lines, heights):
        bbox = draw.textbbox((0, 0), text, font=font)
        w = bbox[2] - bbox[0]
        draw.text(
            ((W - w) / 2, y), text, font=font, fill=color,
            stroke_width=Config.THUMB_TEXT_STROKE_WIDTH, stroke_fill=Config.THUMB_TEXT_STROKE_COLOR,
        )
        y += h + line_gap

    thumb_path = out_dir / output_filename
    img.convert("RGB").save(thumb_path)
    return thumb_path


# ============================================================================
# Main pipeline
# ============================================================================

def is_adlib_line(text):
    """True if a lyrics line is wrapped in parentheses, e.g. '(excuse me)' or
    '(Aa Aa Aa Aa)' -- the existing convention for ad-libs and chorus/hum
    filler that isn't meant to be sung along to precisely. These lines get
    Config.ADLIB_COLOR instead of normal lyric colors when rendered."""
    t = text.strip()
    return len(t) >= 2 and t.startswith("(") and t.endswith(")")


def sanitize_filename_component(name):
    """Strips characters that are unsafe or awkward in filenames across
    macOS/Windows/Linux (\\ / : * ? " < > |) and collapses/trims
    whitespace, so a song title can be dropped straight into an output
    filename. Returns "" for blank/None input -- deliberately does NOT
    invent a fallback name itself, since different callers may want a
    different fallback (e.g. "Karaoke"); that's the caller's call."""
    name = (name or "").strip()
    name = re.sub(r'[\\/:*?"<>|]', "", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name


def read_lyrics_txt(path):
    path = Path(path)
    if path.suffix.lower() == ".rtf":
        print("  Lyrics file is .rtf, converting via macOS 'textutil'...")
        try:
            result = subprocess.run(
                ["textutil", "-convert", "txt", "-stdout", str(path)],
                check=True, capture_output=True, text=True,
            )
            raw_lines = result.stdout.splitlines()
        except Exception as e:
            raise RuntimeError(
                f"Could not auto-convert {path.name} from RTF ({e}). Run manually:\n"
                f'  textutil -convert txt "{path}"'
            )
    else:
        with open(path, encoding="utf-8") as f:
            raw_lines = f.readlines()
    return [l.strip() for l in raw_lines if l.strip()]


def main():
    print("=" * 70)
    print("  KARAOKE VIDEO GENERATOR v15")
    print("=" * 70)

    source_kind, video_source = prompt_video_or_youtube(
        "\nEnter path to the input video/audio file (.mp4/.mp3/etc.), "
        "or paste a YouTube video URL: "
    )

    out_dir = Path(Config.OUTPUT_DIR)
    out_dir.mkdir(exist_ok=True)

    video_path = None
    audio_path = None
    yt_title, yt_uploader = "", ""

    if source_kind == "youtube":
        cookies_browser = prompt_youtube_cookies_browser()
        print(f"\nDownloading audio from YouTube: {video_source}")
        try:
            audio_path, yt_title, yt_uploader = download_youtube_audio(
                video_source, out_dir, cookies_browser=cookies_browser
            )
        except RuntimeError as e:
            print(f"\nERROR: {e}")
            sys.exit(1)

        want_trim = prompt_yes_no(
            "\nTrim the downloaded audio to just the song (skip any intro talk/ads/"
            "outro in the video)? (y/N): ",
            default=False,
        )
        if want_trim:
            start_raw = prompt_text("  Start time in seconds (blank = 0): ", "0")
            end_raw = prompt_text("  End time in seconds (blank = keep to the end): ", "")
            start_sec = float(start_raw) if start_raw.strip() else 0.0
            end_sec = float(end_raw) if end_raw.strip() else None
            print("  Trimming...")
            audio_path = trim_audio_file(audio_path, out_dir, start_sec, end_sec)
    else:
        video_path = video_source

    has_lyrics = input("\nDo you have a lyrics .txt file? (y/n): ").strip().lower().startswith("y")
    lyrics_path = None
    if has_lyrics:
        lyrics_path = prompt_path("Enter path to the lyrics .txt file (one line per lyric line): ")
    else:
        print("No lyrics file -- will attempt automatic transcription with Whisper.")

    print("\nSong info for the bottom ticker and thumbnail (leave blank to skip any):")
    song_title = prompt_text(
        f"  Song title{f' [{yt_title}]' if yt_title else ''}: ", default=yt_title
    )
    film_name = prompt_text("  Film name: ")
    artist_name = prompt_text(
        f"  Artist name{f' [{yt_uploader}]' if yt_uploader else ''}: ", default=yt_uploader
    )

    is_duet = prompt_yes_no(
        "\nIs this song a genuine duet with two distinct singers/voices? (y/N): ", default=False
    )
    Config.ENABLE_VOICE_COLORING = is_duet

    voice_overrides_path = None
    if is_duet:
        has_overrides = prompt_yes_no(
            "Do you have a hand-corrected voice-assignment file from a previous run's "
            "line_timing_preview.txt to apply (instead of trusting the auto pitch-classifier)? (y/N): ",
            default=False,
        )
        if has_overrides:
            voice_overrides_path = prompt_path(
                "Enter path to the corrected line_timing_preview.txt: "
            )

    device = get_device()
    print(f"\nUsing device: {device}")

    print("\n[1/6] Preparing audio...")
    if source_kind == "youtube":
        clip_path = None
        print(f"  Using downloaded YouTube audio: {audio_path}")
    else:
        clip_path, audio_path = extract_clip(video_path, out_dir, Config.TRIM_START_SEC, Config.TRIM_END_SEC)

    print("\n[2/6] Separating vocals from instrumental (this can take a while)...")
    vocals_path, instrumental_path = separate_audio(audio_path, out_dir, device)

    print("\n[3/6] Building lyric timing...")
    lines = None
    if lyrics_path:
        lyric_lines_text = read_lyrics_txt(lyrics_path)
        print(f"  Loaded {len(lyric_lines_text)} lyric line(s) from file.")
        print("  Scanning the raw (pre-separation) audio for the vocal-activity window, to "
              "anchor forced alignment and avoid drift across leading/trailing instrumental...")
        vocal_window = detect_vocal_window(audio_path)
        print("  Aligning your lyrics directly to the vocal audio (forced alignment)...")
        try:
            lines = forced_align_lyrics(vocals_path, lyric_lines_text, Config.FORCED_ALIGN_LANGUAGE, device,
                                         out_dir, vocal_window=vocal_window)
            print(f"  Forced alignment placed {len(lines)}/{len(lyric_lines_text)} line(s) on the timeline.")
            vocal_blocks = [(l["start"], l["end"]) for l in lines]
        except Exception as e:
            print(f"  Forced alignment failed ({e}); falling back to Whisper-based timing.")
            whisper_result = run_whisper(vocals_path, "cpu")
            vocal_blocks = segments_as_blocks(whisper_result)
            if vocal_blocks:
                allocation_blocks = merge_blocks_to_target_count(vocal_blocks, len(lyric_lines_text))
                lines = allocate_lines_to_blocks(lyric_lines_text, allocation_blocks)
            else:
                duration = get_audio_duration(instrumental_path)
                lines = allocate_lines_to_blocks(lyric_lines_text, [(0.0, duration)])
    else:
        print("  No lyrics file -- using Whisper's transcribed text directly.")
        whisper_result = run_whisper(vocals_path, "cpu")
        vocal_blocks = segments_as_blocks(whisper_result)
        lines = build_lines_from_whisper_text(whisper_result)

    print("  Checking for lines too wide to fit the display panel...")
    lines = split_long_lines(lines)

    print("  Checking for anomalously long word durations (e.g. an unlyriced chorus hum absorbed into a word's timing)...")
    cap_anomalous_word_durations(lines)
    flag_slow_lines(lines)

    print("\n[4/6] Voice classification for duet color separation...")
    if Config.ENABLE_VOICE_COLORING:
        try:
            classify_voices(vocals_path, lines)
        except Exception as e:
            print(f"  Voice classification failed ({e}); all lines will use MALE (single palette).")
            for l in lines:
                l["voice"] = "MALE"
    else:
        print("  Skipped (not marked as a duet) -- all lines use the single default palette.")
        for l in lines:
            l["voice"] = "MALE"

    if voice_overrides_path:
        print(f"\n  Applying hand-corrected voice assignments from {voice_overrides_path}...")
        overrides = read_voice_overrides(voice_overrides_path)
        apply_voice_overrides(lines, overrides)

    print(f"\n  Line timing preview ({len(lines)} line(s)):")
    preview_path = out_dir / "line_timing_preview.txt"
    with open(preview_path, "w", encoding="utf-8") as pf:
        for l in lines:
            voice_tag = f"[{l.get('voice','MALE')}]" if Config.ENABLE_VOICE_COLORING else ""
            row = f"  [{l['start']:7.2f} - {l['end']:7.2f}] {voice_tag:9s} " + " ".join(w["text"] for w in l["words"])
            print(row)
            pf.write(row.strip() + "\n")
    print(f"  (also saved to {preview_path})")

    duration = get_audio_duration(instrumental_path)
    ticker_text = build_ticker_text(song_title, film_name, artist_name)

    # Per-song output filenames (not per-run-unique -- re-rendering the same
    # song again is expected to overwrite its own prior output, same as
    # before; this just stops DIFFERENT songs from overwriting each other's
    # final video/thumbnail, which they did before since both were always
    # named identically every run). Everything else in out_dir (working
    # files like vocals.wav, line_timing_preview.txt, etc.) is unchanged and
    # still shared/overwritten per run -- only these two kept deliverables
    # are now named per-song; move/copy them out of out_dir if you want to
    # keep more than the latest run's intermediate files too.
    song_name_for_files = sanitize_filename_component(song_title) or "Karaoke"
    video_filename = f"{song_name_for_files} Karaoke.mp4"
    thumb_filename = f"{song_name_for_files} Thumbnail.png"

    print("\n[5/6] Rendering video...")
    final_out = render_video(lines, vocal_blocks, duration, instrumental_path, out_dir, ticker_text,
                              output_filename=video_filename)

    print("\n[6/6] Generating thumbnail...")
    thumb_out = generate_thumbnail(song_title, film_name, artist_name, out_dir, output_filename=thumb_filename)

    print("\n" + "=" * 70)
    print(f"  DONE! Video saved to:     {final_out.resolve()}")
    print(f"        Thumbnail saved to: {thumb_out.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()
