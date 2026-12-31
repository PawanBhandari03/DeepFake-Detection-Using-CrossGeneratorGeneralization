# Video demo rehearsal checklist (do this yourself, twice, before 10 Jan)

Run through this out loud, twice, on a day Rahul's current model is in the repo. Time it — aim for
under 5 minutes for the three clips plus the honest-limits line.

## Setup (once)
- [ ] `git pull` on `bhoomi-video`, confirm `rahul-video` is merged or pulled in alongside it.
- [ ] `streamlit run prototype/video_app.py` (or `app.py` for the full app) — confirm it opens with no
      error before anyone is watching.
- [ ] Have 3 clips ready in one folder, already renamed so you don't fumble: one real, one fake
      (Celeb-DF), one of your own failure cases (e.g. `real_long.mp4` or `real_noface.mp4`).

## The three runs
1. **Real clip** → upload → say out loud what you expect (Likely Authentic or Needs Human Review)
   before the result appears, then read the actual Trust Score, verdict, timeline and top frames.
2. **Fake clip (Celeb-DF)** → same, expect Likely Manipulated, read the actual result.
3. **Failure case** → upload a clip you already know the model gets wrong (from
   `docs/Video_Test_Failures.md`) → when it comes out wrong, say so immediately and explain why, using
   the line below. Do not look surprised — you already know this one fails.

## What to say about the failure case (memorise this, don't read it)
> "This one is a known problem we found through our own testing. The app's live face crop doesn't
> yet match the crop the model was trained on, so it over-flags real footage like this. Rahul is
> fixing the crop margin now; it's already moved Celeb-DF accuracy from 0.57 to 0.66 through the app,
> against 0.79 in the lab. It's one of the two honest limits in our Phase 2 summary."

## If asked "why not just show clips that work?"
> "Because a demo that only shows the easy cases doesn't tell you anything about the system. We'd
> rather show you a real failure and explain it than hide it."

## Timing
- [ ] First rehearsal: time it, note where you hesitate.
- [ ] Second rehearsal: fix those spots, time it again.
- [ ] Say the two honest-limit lines (crop mismatch, AI-video gap) from memory, not from a screen.
