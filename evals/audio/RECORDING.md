# Recording the human clips

Ten clips, one per entry in [`../asr_script.json`](../asr_script.json), read by a person.
They are the half of the speech evaluation that TTS cannot stand in for.

## How

1. Open the script and read each `text` **exactly as written**, numbers included
   ("Pain 3 out of 10", not "pain three"). Normal speaking pace, normal room, no effort
   to sound clear or to add noise: the point is ordinary speech.
2. One file per entry, named by its id: `s01`, `s02`, ... `s10`. Any format is fine
   (iPhone Voice Memos gives `.m4a`; QuickTime Player > File > New Audio Recording gives
   `.m4a` too).
3. Put the files in `evals/audio/human/raw/`, then run

       python -m evals.make_asr_audio --convert-human

   which writes `evals/audio/human/<id>.flac` at 16 kHz mono, the format whisper.cpp expects.
4. If you stumble, record that entry again rather than keeping a flawed take. A stumble is
   worth measuring too, but it should be a second file (`s04_b`) so the first stays clean.
5. A whole second reading (for instance a careful one, after seeing what the first got wrong)
   goes in as `s01_b` ... `s10_b`. The evaluation reports `<id>_<take>` files as their own
   condition (`human-b`) next to the first take; it never replaces the first take, since the
   difference between the two is part of the result.

## Don't

- Don't read from this page; read from the JSON so the reference text and the spoken text
  are the same string.
- Don't record anyone else. The recordings are not committed (`evals/audio/human/` is
  git-ignored); their transcripts and scores are, in `results/summaries/asr.json` and the
  `asr-human-*.json` files beside it.
