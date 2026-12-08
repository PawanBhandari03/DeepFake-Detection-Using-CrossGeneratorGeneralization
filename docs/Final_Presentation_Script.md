# Final Presentation Script — Deepfake Detection with Cross-Generator Generalization

> **For:** The Perceptrons (Pawan, Rahul, Bhoomi) · **Use with:** `Final Project Presentation.pptx` (41 slides) · **Guide:** Dr. G. M. Bhandari
>
> Read your own part twice and the "Key facts" box once. Speak in your own words; the lines below are a guide, not something to read out.

## 1. The project in 30 seconds

AI tools (ChatGPT, Gemini, Midjourney, Flux) now make pictures that look real. Most detectors only work on the generator they were trained on. We built a web app that checks whether an image is a **real photo or AI-generated**, also for **generators it never saw in training**. It gives a **Trust Score (0–100)**, a **verdict** (Likely Authentic / Needs Human Review / Likely AI-generated), a **heatmap** and a **plain-language explanation**. The image part is built, tested and live; video and document analysers are designed for the next phases.

## 2. Key facts (everyone should know these)

| Question | Answer |
|---|---|
| Model | **Frozen CLIP ViT-L/14** (made by OpenAI, not trained by us) + **our own small classifier** (logistic regression: 768 weights + 1 bias) |
| What we trained | Only the small classifier ("head"), on CLIP's features. Never say "we trained a neural network from scratch". |
| Training data | Public datasets from Hugging Face: **OpenFake** (real photos + about 60 AI generators, incl. ChatGPT and Gemini) and **DiffSeg30k** (AI-edited photos). About **30,000 images** |
| How | Each image → 10 patches of 224×224 at full resolution (centre + 3×3 grid) → saved as JPEG 95 → CLIP turns each patch into 768 numbers. Ran on a **free Kaggle GPU**: **414,433 patches**. Every training image also got a randomly damaged copy (resize, blur, JPEG) |
| Scoring | Average of the 10 patch scores → probability (Platt scaling) → **Trust Score = 100 × (1 − p)** |
| Verdict bands | **54 or more** = Likely Authentic · **17 or less** = Likely AI · in between = Needs Human Review |
| Main result | **AUC 0.982** on **20 generators never used in training** (1,200 real + 2,192 AI test images); 94% of AI images caught, 92% of real photos accepted, accuracy 93.2% |
| Baseline | EfficientNet-B0 trained on the same images: **AUC 0.831** (ours 0.982) |
| ChatGPT / Gemini | ChatGPT 89% caught, Gemini 94% caught. **Proof model** (never saw any OpenAI or Google image): still 84% and 98% |
| Calibration | Calibration error fell from 0.106 to 0.034 |
| Our own photos | ChatGPT edits: AUC 0.95 (10 pairs). Gemini edits: AUC 0.92 (47 pairs). 38 of 47 real originals called Authentic |
| Speed / hardware | About 10–15 s per image on a laptop CPU, about 1.5 GB memory, no GPU needed, uploads never stored |
| Tools | Python, PyTorch, open_clip, scikit-learn, Pillow, NumPy, Streamlit; Kaggle for the GPU; GitHub + Streamlit Cloud for hosting |
| Live app | https://deepfake-detector-perceptrons.streamlit.app |

## 3. How the project went (Reviews I–IV and after)

| Stage | What we showed / did |
|---|---|
| **Review I** | Topic: merged two ideas into one "content authenticity" system (images, videos, documents). Problem statement and objectives. |
| **Review II** | Literature survey (UniversalFakeDetect / Ojha et al. 2023, GenImage, FaceForensics++, DocTamper, Platt calibration). Found the research gap: detectors fail on new generators. |
| **Review III** (28–29 Sept) | Requirement analysis: SRS (7 functional requirements, CPU-only, never store uploads), first prototype app (v1 on Stable Diffusion only, v2 on about 6,000 images). Guide asked: "What about new generators in future?" |
| **After Review III** | Teacher feedback: weak on ChatGPT/Gemini and compressed images (v2 caught only 14% after JPEG). So we built **v3**: OpenFake data, Kaggle GPU, damaged-copy training, calibration, proof model. Deployed it. |
| **Review IV** (26 Oct) | System design: architecture, UML, DFD, sequence and class diagrams; research paper. |
| **After Review IV** | EfficientNet baseline (0.831), robustness tests, team photo tests (ChatGPT and Gemini pairs), Gemini watermark alert, notices for drawings / small / WhatsApp images, redrawn DFD 0/1/2 and use case (HOD's feedback), reports (Abstract, Synopsis, Stage 1), research paper submitted for publication. |

## 4. Who presents what (about one third each)

| Speaker | Slides | Topic |
|---|---|---|
| **Bhoomi** | 1–14 | Introduction, problem, objectives, literature survey, architecture, UML and DFD diagrams |
| **Rahul** | 15–28 | Class diagram, algorithm, data, training, deployment, requirements, plan, first results |
| **Pawan** | 29–41 + live demo | Test results, comparison, applications, conclusion, future scope, demo |

**Work share (say this if asked "who did what"): about one third each.**

| Member | Responsible for |
|---|---|
| **Pawan** | Model pipeline (Kaggle feature extraction, training v3 and the proof model, calibration), the Streamlit app and deployment, research paper |
| **Rahul** | Datasets and testing: dataset study (OpenFake, DiffSeg30k), preprocessing and augmentation, ChatGPT/Gemini test images (22 Gemini pairs, 20 ChatGPT images), test cases, project plan and schedule |
| **Bhoomi** | Requirements and design: SRS, literature survey, UML/DFD diagrams, 30 phone photos and their Gemini edits (also used to build the Gemini-watermark check), project reports |

Each person should be able to explain their own area if the examiner asks follow-up questions.

## 5. Slide-by-slide script

### Bhoomi — slides 1–14

1. **Title.** "Good morning. We are The Perceptrons. Our project is Deepfake Detection with Cross-Generator Generalization, guided by Dr. G. M. Bhandari."
2. **Introduction (contents).** Read the headings quickly; say you will cover the problem, design, model, results and demo.
3. **Problem Statement.** AI images look real; existing detectors fail on new generators; people need an answer they can understand, not just "fake".
4. **Introduction.** Tools like Stable Diffusion, Midjourney, ChatGPT and Gemini; checking by eye is unreliable; detectors trained on one generator fall close to chance on the next.
5. **Objectives.** Detect AI images including unseen generators; give a Trust Score and a verdict with a review band; explain with a heatmap; run on a normal CPU and never store uploads.
6. **Literature Survey.** Key paper: Ojha et al. (CVPR 2023) — a small classifier on frozen CLIP works across generators. GenImage and OpenFake are cross-generator benchmarks. Gap: no simple, explainable tool tested on today's generators.
7. **System Architecture.** Upload → validation (checks the real file type) → image analyser (patches, CLIP, head) → calibration → Trust Score, verdict, heatmap, explanation. Video and document analysers are designed (dashed).
8. **UML Diagrams.** List the diagrams that follow.
9. **Use Case.** Actors: user, project team (admin), hosting platform. User: upload, try a sample, see score, heatmap, explanation. Admin: collect data, train, calibrate, evaluate, deploy.
10. **DFD Level 0.** Whole system as one process: user sends an image, gets a Trust Score and report; datasets and the model hub feed the system.
11. **DFD Level 1.** Main processes: 1.0 validate, 2.0 analyse, 3.0 calibrate and verdict, 4.0 file-type and watermark checks, 5.0 explanation and report, 6.0 training (offline). Data stores D1–D5.
12. **DFD Level 2.** Opens 2.0 and 3.0: cut 10 patches → JPEG 95 → CLIP → score each patch → average; then Platt scaling → Trust Score → verdict band.
13. **Control Flow.** Upload → valid file? → analyse → score → which band → show result; invalid file → error message.
14. **Sequence Diagram.** User → web interface → validation → image analyser → scoring → explanation → back to the user. Hand over: "Rahul will explain the algorithm and the model."

### Rahul — slides 15–28

15. **Class Diagram.** Main classes: ContentRouter, ImageAnalyser, ClipEncoder, LinearHead, TrustEngine, ReportBuilder; video and document analysers designed.
16. **Algorithm.** Ten patches → JPEG 95 → CLIP features → patch score s = w·z + b → average → p = sigmoid(a·s + c) → T = round(100(1 − p)) → verdict.
17. **Data Preprocessing.** We do **not** resize (resizing removes the fine traces). Ten 224×224 patches at full resolution. Every patch is saved as JPEG 95 so real and AI images have the same file history (otherwise the model just learns "PNG = AI").
18. **Data Augmentation.** Every training image also gets a damaged copy: resized, blurred, JPEG 50–95. Reason: people share compressed images. Effect: AI images caught after JPEG 70 went from 14% (old model) to 66%.
19. **Preprocessing Results.** Show the 10 patches and the three training copies.
20. **CLIP Encoder and Trained Head.** CLIP (OpenAI, 400 million images) is frozen — it is the "eyes". We train only the small head (768 weights + 1 bias) with logistic regression. Features extracted once on a free Kaggle GPU (414,433 patches); training then takes minutes on a laptop. Result AUC 0.982; baseline 0.831.
21. **Deployment.** Streamlit web app, hosted free on Streamlit Community Cloud from GitHub. Upload → Trust Score, verdict, heatmap, explanation; warns about drawings, small images, compressed images, and the visible Gemini watermark.
22. **Hardware/Software.** Windows/Linux, any 64-bit CPU, 2 GB RAM for the app; Python 3.11, PyTorch, open_clip, scikit-learn, Streamlit; free Kaggle GPU for training.
23. **Project Plan.** Three phases in 26 weeks: Image (done), Video, Document.
24. **Project Schedule.** Gantt chart; Phase 1 complete, reports done.
25. **Results (interface).** The web page: upload, choose a sample, results appear.
26. **Result: Real Photograph.** Phone photo → Trust 90 → Likely Authentic, heatmap mostly green.
27. **Result: AI Image.** Trust near 0 → Likely AI-generated, explanation sentences.
28. **Result: Gemini Watermark.** If the visible Gemini sparkle is in the corner, the app shows an alert. Hand over: "Pawan will show the tests and the live demo."

### Pawan — slides 29–41 and demo

29. **Result: Drawing.** Drawings and graphics are not photos, so the app sends them to Needs Human Review with a notice.
30. **Cross-Generator Test Page.** The app shows results of every model on unseen generators.
31. **ROC-AUC graph.** AUC on all 20 unseen generators 0.982; ChatGPT 0.972; Gemini 0.985; proof model 0.957 and 0.984.
32. **Comparison with Baseline.** EfficientNet-B0 trained on the same data: 0.831. Ours: 0.982. A frozen general encoder generalises better than a network trained end to end.
33. **Confusion Matrix and ROC.** 1,110 of 1,200 real accepted, 2,050 of 2,192 AI caught, accuracy 93.2%.
34. **Tests on Team Photographs.** Our own phone photos edited in ChatGPT and Gemini: the edit scores as more AI-like than the original in every pair; AUC 0.95 (ChatGPT) and 0.92 (Gemini); many Gemini edits go to Needs Human Review instead of a wrong answer.
35. **Test Cases.** Real photo, ChatGPT edit, Gemini image with the mark, drawing, very small image, corrupt JPEG, renamed text file, empty file, PDF — expected vs actual all pass.
36. **Applications.** Newsrooms, social-media moderation, banks/KYC screening (planned), education, checking images received on WhatsApp.
37. **Conclusion.** Frozen CLIP + small trained head + damaged-copy training + calibration: AUC 0.982 on unseen generators, 92% real photos accepted, explainable output, runs on a CPU.
38. **Future Scope.** Video analyser (FaceForensics++, Celeb-DF), document analyser (U-Net, OCR, rule checks), pixel-level maps for small edits, better robustness to compression, separate frontend with an API.
39–40. **References.** "Main references are Ojha et al. 2023 and OpenFake; the full list of 32 is in the paper."
41. **Thank you.** Then the **live demo**.

## 6. Live demo (Pawan, about 2 minutes)

1. Open the live link (open it once in the morning so it is awake; backup: `.venv\Scripts\streamlit run prototype\app.py` on the laptop).
2. **Real photo:** sample `real / real_03` or `real_08` → Trust 97–99, Likely Authentic.
3. **AI image:** sample `midjourney-v7 / 01` or `chatgpt_gpt-image-1.5 / 02` → Trust 0–2, Likely AI.
4. Show the **heatmap** tab and the **Why?** sentences.
5. Avoid `chatgpt_gpt-image-1.5_11` (the model misses it). If an examiner uploads their own image and it goes to *Needs Human Review*, explain that this is the safe answer by design.

## 7. Likely questions — short answers

- **Did you train the model?** We trained the classifier head; CLIP is a frozen pretrained encoder. This is transfer learning (linear probing), the method of Ojha et al. 2023.
- **Why CLIP?** It was trained on 400 million images, so its features are general; a small head on top cannot memorise one generator, so it works on new ones.
- **What is "cross-generator"?** We test on generators that were not in the training data, the same situation as a new AI tool coming out.
- **How do you prove it?** The proof model never saw any OpenAI or Google image and still catches 84% of ChatGPT and 98% of Gemini images.
- **What is AUC?** The chance that a random AI image gets a higher AI score than a random real photo. 1.0 is perfect, 0.5 is guessing. Ours is 0.982.
- **What is the Trust Score?** 100 × (1 − probability of AI). High = looks real.
- **Why a "Needs Human Review" band?** Wrongly calling a real photo fake can harm a person, so unsure cases go to a person.
- **Why patches and no resizing?** Resizing destroys the fine traces generators leave; patches keep full resolution and give the heatmap.
- **Why JPEG 95 on every patch?** So the model cannot cheat by learning the file format (many AI images are PNG).
- **Weaknesses?** Heavily compressed or screenshotted images (at JPEG 50 only 38% caught); small edits inside a real photo; Gemini edits often go to review.
- **Gemini watermark?** Gemini puts a small sparkle in the corner; we detect it and show it separately — it is a provenance marker, not the detector's evidence.
- **Why not video and documents yet?** They are designed (architecture, algorithms, datasets) and are Phases 2 and 3; the 26-week plan builds images first.
- **Research paper?** Written and checked (Turnitin: about 2% in the body; 21% overall, mostly the reference list); submitted to a journal.

## 8. Limits and future scope (say these honestly)

- Results exist for images only; video and documents are designed, not built.
- Compressed, resized or screenshotted images are harder; the app usually asks for review instead of a confident wrong answer.
- The heatmap is coarse (3×3); a finer 6×6 view exists but pixel-level maps are future work.
- Next: video analyser, document analyser, pixel-level maps, stronger compression robustness, more phone photos, separate frontend with an API.
