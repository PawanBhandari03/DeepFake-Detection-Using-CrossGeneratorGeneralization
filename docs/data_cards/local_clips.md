# Data card: local demo clips

| Field | Value |
|---|---|
| Name | local (own clips) |
| Source | Phone clips recorded by the team, plus a few AI-generated clips (e.g. Gemini) |
| License / terms of use | Our own recordings; AI clips used for internal testing only, not redistributed |
| Role in our project | Demo and failure testing only. Never used for training or for reported AUC |
| Number of videos (real / fake) | _fill in after `video_data.py local`_ |
| Sampling | 2 frames per second, at most 30 frames per video, YuNet face detector |
| Split rule | by `source_id` (here: the file name) |
| Known problems | Very small set; real and fake clips come from different devices, so any model could learn the device instead of the fake |
