# transcripts

Weekly speaker-labeled transcripts of Christ Church (christchurchgr.org) Sunday
services, as a Word document per service in `output/<episode-slug>.docx`. The
document runs from the start of the service through the sermon and its closing
prayer; songs are left out rather than shown as garbled sung lyrics.

**Paused since 2026-12-28 (his call):** the workflow is switched off, so nothing runs. That week's service
("A People of Joy Between the Advents") had failed four times with "no worship guide found". To start again, on GitHub:
Actions, weekly transcript, Enable workflow. It only ever takes the latest service, so weeks missed while paused have to be
run by hand with their episode URL.

## How it works

`main.py` runs these in order:

1. **Find the service** (`fetch_episode.py`). `christchurchgr.org/sermons` is a
   client-rendered Next.js app with no real links in the static HTML, so a
   headless browser (Playwright) reads the rendered page: the latest
   `/episode/<slug>`, its "Listen to the entire service here" audio and its
   "Worship Guide" PDF. If the full recording isn't posted yet, the run ends
   with nothing to do.
2. **Read the worship guide** (`worship_guide.py`). The PDF is real text and
   lists the whole order of service: every song, prayer and reading, and who
   leads each spoken part. This is the ground truth for who is speaking and
   when it is music. A guide that yields no items fails the run rather than
   writing an empty document.
3. **Transcribe** (`transcribe.py`). Downloads the audio and runs
   [faster-whisper](https://github.com/SYSTRAN/faster-whisper) on the runner's
   CPU: free, no API key. The model is set by `WHISPER_MODEL` in the workflow
   (`large-v3`). Lines the transcriber stutters out (the same words repeated
   faster than anyone speaks) are dropped.
4. **Align** (`align.py`, plus the section-boundary passes in `main.py`). The
   service is one speaker at a time in the guide's order, so who is speaking
   comes from position, not voice recognition. Printed scripture and lyrics
   are matched against the transcript to pin exact times; scripted closings
   ("Amen", "the word of the Lord") end sections; the rest is filled in between
   by typical lengths and pauses. A recording that matches nothing in the guide
   is refused as the wrong recording.
5. **Flag the guesses** (`review.py`). Splits that rest only on pauses and
   typical lengths, and sections that came out suspiciously short, go in a
   "Please check" list at the top of the document.
6. **Render** (`render.py`). Writes the .docx, cut off after the sermon.

## Running

It runs in GitHub Actions only. `faster-whisper` needs `av`, which has no
Windows-ARM64 build, so it can't transcribe on Kyle's PC; `main.py` still
imports there for testing the parts that don't transcribe.

To rebuild one service, run the **weekly transcript** workflow by hand on
GitHub (Actions tab → weekly transcript → Run workflow) and paste the episode
URL. Delete that episode's `.docx` from `output/` first, or the run skips it as
already done.

## Automation

`.github/workflows/weekly.yml` runs every 4 hours. Each run resolves the latest
episode and skips it if `output/<slug>.docx` already exists, so the first
successful run after the recording is posted does the work, and a failed run is
simply retried 4 hours later, never producing two documents for one service.

- The job has a 4-hour ceiling; transcribing a service with `large-v3` takes
  most of an hour.
- The raw timestamped transcript (`output/*.segments.json`) is gitignored and
  kept as a build artifact instead, so alignment can be re-tuned offline
  without re-transcribing.
- The browser install and the final push are each retried; the push rebases
  first, so a commit landing during the run doesn't throw away the finished
  transcript.
- `requirements.txt` is pinned to the versions of a run that transcribed a
  whole service (PyAV 19 broke faster-whisper on 2026-10-05). Bump them
  deliberately and watch a run that actually transcribes.

No secrets are needed.

## Known faults

- **The Nov 15, 2026 transcript is mis-split.** The Invocation runs to 1,361
  words, opens with song lyrics and swallows most of the first half of the
  service; the Call to Confession holds the Declaration's words. Left
  as it is (his call, 2026-12-22). The likely cause is that week's guide: it lists a "Prayer"
  before the Call to Worship, and its songs sit differently from most weeks.
