# Data card: Celeb-DF v2

| Field | Value |
|---|---|
| Name | Celeb-DF v2 |
| Source / link | Official release: https://cse.buffalo.edu/~siweilyu/celeb-deepfakeforensics.html (Pawan's request was approved; the Drive copy is the preferred source). Kaggle copies used meanwhile: crops inside `omkarpphadtare/dfds-mtcnn`; full videos at https://www.kaggle.com/datasets/reubensuju/celeb-df-v2 (third party, 10.2 GB, 6,529 mp4, licence "Unknown") |
| License / terms of use | Non-commercial research only, no redistribution (authors' terms). The Kaggle copies are not official and not verified byte for byte |
| Access (how we got it, date) | Crops: public Kaggle mirror read through its API on 2026-12-29. Official Drive copy: pending Pawan's private link (the link is never written into the repo) |
| Role in our project | TEST ONLY. Never used to train or to choose thresholds |
| Number of videos (real / fake) | In our crop set: 890 real (590 Celeb-real + 300 YouTube-real) + 300 fake (sampled from Celeb-synthesis). The full release listed on Kaggle has 590 + 300 real and 5,639 fake, which matches the numbers in the Celeb-DF paper |
| Number of face crops | 23,800 (20 per video, 224x224) |
| Sampling | same as FF++ crops: 20 frames per video, MTCNN, centre-crop fallback |
| Split rule | every video in `test` (dataset `celebdf`) |
| Compression | different from FF++ c23 |
| Same processing for real and fake? | yes, and the same pipeline as the FF++ training crops |
| Known problems | Our crop set has 300 fakes against 890 real, the reverse of the full release (5,639 fake vs 890 real), so report AUC and not only accuracy. Sampling of the 300 fakes is not documented by the uploader. YuNet check: 1.7% (real) and 2.5% (fake) of 120 sampled frames had no detected face. Different compression and different identities from FF++ is the point of the test |

## Notes
Cite: Li et al., "Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics", CVPR 2020.
When the official Drive copy arrives, the full 5,639 fakes can be cropped with the same MTCNN settings for a larger test.
