# Data card: FaceForensics++ (c23), ready-made face crops

| Field | Value |
|---|---|
| Name | FaceForensics++ c23, as face crops from Kaggle `omkarpphadtare/dfds-mtcnn` |
| Source / link | Kaggle mirror https://www.kaggle.com/datasets/omkarpphadtare/dfds-mtcnn (crops of the FF++ c23 videos). Full videos also exist at https://www.kaggle.com/datasets/xdxd003/ff-c23 (17.9 GB, 7,000 mp4, 178k downloads) |
| License / terms of use | Kaggle page says MIT for the crops; the original FF++ terms (non-commercial research, no redistribution) still apply. Official access request to the FF++ authors is pending. Not verified byte for byte against the official release |
| Access (how we got it, date) | Public Kaggle mirror, metadata and file lists read through Kaggle's public API on 2026-12-29. Crops are not downloaded to the laptop and not committed |
| Role in our project | train / val / test (70/15/15) |
| Number of videos (real / fake) | 2,800 in the crop set: 1,000 real + 1,800 fake (300 each of Deepfakes, Face2Face, FaceSwap, FaceShifter, NeuralTextures, DeepFakeDetection) |
| Number of face crops | 56,000 (20 per video, 224x224 jpg) |
| Sampling | 20 evenly spaced frames per video, MTCNN (facenet-pytorch), centre-crop fallback when no face is found |
| Split rule | by `source_id`. A fake `283_313` joins real videos 283 and 313 in one group; DeepFakeDetection videos are grouped by actor id. 543 groups, largest 26 videos. `check_no_leak` passes |
| Compression | c23 (H.264, CRF 23) |
| Same processing for real and fake? | yes, one pipeline for all videos |
| Known problems | Only 300 of 1,000 fakes per method are in the set. MTCNN fallback produces non-face crops: sampled with YuNet, 0.8% (real) and 4.2% (fake) of 120 frames each had no detected face; not removed. The detector and frame count differ from the project's own `video_frames.py` (YuNet, 2 fps, max 30). Different compression from Celeb-DF. Real:fake is about 1:1.8 here |

## Notes
Split sizes (videos): train 686 real / 1,270 fake, val 165 / 264, test 149 / 266. The listing of the Kaggle dataset
was read to the end (79,802 files, 3,990 video folders) and matches the metadata csv. The full record is in
`verification.json`. Cite: Rossler et al., "FaceForensics++: Learning to Detect Manipulated Facial Images", ICCV 2019.
