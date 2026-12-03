# A take's finished clauses (`takes/<id>/clauses.txt`)

For Shuush's speculative cleanup. Fork-only, since 2026-12-03.

## Why it exists

The final pass (`[parakeet] streaming_final_pass`) decodes each clause the
speaker finishes while they keep speaking (`src/transcribe/incremental.rs`):
when they pause for `final_pass_pause_secs` (0.45 s) after at least
`final_pass_min_clause_secs` (3 s) of take, the audio up to the middle of that
pause is decoded offline with full context and vocabulary rescoring, exactly
as the stop would decode it, and that text is final. Cleanup that starts on
these clauses before the key comes up builds on final text. Cleanup that
starts on the live preview does not: the final pass changes preview words.

## Where and when

- Path: `$XDG_RUNTIME_DIR/voxtype/takes/<id>/clauses.txt`, the take's own
  directory (0700, tmpfs). File mode 0600.
- Written only for a take that has a take directory (Shuush's toggle or
  `shuush do` wrote `take_id`) and only while Shuush's field verdict
  (`privacy`) says `known…` (no `privacy` file at all, a Shuush from before
  the verdict, counts as known). While it is `pending`, clauses are held in
  the daemon's memory and written within 0.1 s of it turning `known…`.
- **Never for a private take.** Not when the take is private at its start
  (`pp_private`, or `sensitive_field` exists), and the file is removed within
  0.1 s when the take turns private later (Shuush writes `pp_private`, the
  `privacy` verdict says `private…`, the field becomes sensitive, or
  post-processing marks it private), whether or not another clause comes.
  After that nothing is written for the take again. An `unknown…` verdict
  never gets a file.
- A take recorded while an earlier one is still being transcribed or
  delivered (`[audio] queue_dictations`) gets its own file in its own
  directory, the same way. Its clauses are decoded only while the earlier
  take's final pass is not running, so they can arrive in a burst.
- Removed when the take ends: when the daemon writes the take's
  `take_outcome` line, which is after post-processing (Shuush's cleanup) has
  returned. A cancelled take ends the same way; a cancelled queued take's
  file goes with the cancel. A clause still being decoded at the end is
  never written after the removal (the two take the same lock).
- It is the only file the daemon writes a take's words to.

## Format

UTF-8 text, one committed clause per line, in the order spoken:

```text
<clause 1>\n
<clause 2>\n
```

- Each line is appended whole with one `write(2)` on an `O_APPEND` file, and
  always ends with `\n`. A reader that sees a last line without `\n` read it
  mid-write: ignore that line and read again later.
- Lines are never rewritten or removed while the file exists; new ones are
  only appended. Count lines to know which clauses are new.
- A clause has no line breaks inside (whitespace is collapsed to single
  spaces) and is never empty.
- No counts, timestamps or other fields: just the text.
- The text is the final pass's decode after the daemon's text processing
  (`[text]`: filler filter, replacements, spoken punctuation when on), the
  same processing the transcript handed to post-processing gets. Smart
  auto-submit's trailing "submit" is only ever stripped from the whole
  transcript.

## How it relates to the transcript

The transcript the daemon hands to the post-process command (stdin) is
normally the clauses joined with single spaces, then a space and the rest of
the take (what was said after the last clause), so the joined clauses are a
prefix of it. Check that before reusing anything built on them. They differ
when:

- the take ended with less than `final_pass_min_clause_secs` said after its
  last clause (a few words, or only a breath): that stretch is decoded
  together with the last clause, never alone, and that decode replaces the
  last clause. All lines but the last are still a prefix of the transcript;
- the take's vocabulary changed before the stop (Shuush rewrote the profile's
  `terms_file`, or the take's profile changed): clauses decoded with the old
  terms are decoded again at the stop at the same cuts, and their text may
  change;
- a `[text] replacements` phrase spans a clause boundary (it is replaced in
  the transcript, not in either clause);
- the take turned private (then there is no file);
- the final pass failed, or was skipped because the streamed text ended
  cleanly (`streaming_final_pass_skip_when_clean`), and the streamed text
  was delivered instead.

A clause is a stretch between pauses, not necessarily a sentence: it can end
mid-sentence, and since each clause is decoded on its own, a clause usually
starts with a capital letter and ends with punctuation the whole-take decode
might have put differently. Clauses are at least `final_pass_min_clause_secs`
of audio (a stretch of continuous speech is cut at
`final_pass_segment_secs`).

## Reading it

Poll the file (it lives on tmpfs; a stat every 100–200 ms is cheap) or watch
the take directory with inotify for `IN_MODIFY`/`IN_CREATE` on `clauses.txt`.
Missing file: no clause yet, a private take, or a take whose verdict is still
pending.
