# Video test failures (for Rahul)

One row per problem found while testing the Video tab. Write the reason too.

| Date | Clip | What happened | Likely reason | Status |
|---|---|---|---|---|
| 2026-12-28 | `demo_clip_a.mp4` (synthetic, built from still face images) | Trust Score 0/100, "Likely AI-generated / Manipulated", 64% of faces suspicious | The clip is a slow zoom over still images, not a real video; not a meaningful test | Noted, no action |
| 2026-12-28 | `demo_no_face.mp4` | _to run_ | Expect the whole-frame fallback or a clear "no face" message | To test |

## Still to test (from the plan)
- [ ] short clip, long clip (over 30 s)
- [ ] clip with no face
- [ ] clip with many faces
- [ ] phone video (vertical, HEVC)
- [ ] AI-generated clip (Gemini / Veo / Sora)
