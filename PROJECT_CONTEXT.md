# PROJECT_CONTEXT: SignLang (ASL fingerspelling to speech)

Hand this file to any AI assistant or developer to bring them up to speed.
Last verified: 2026-12-10, Fedora 44, x86_64, glibc 2.43.

Status labels used below: **VERIFIED** = confirmed on the author's machine,
**READ FROM CODE** = seen in the source but not run separately,
**PLANNED / UNTESTED** = not done yet.

---

## 1. What this is

A real-time American Sign Language **fingerspelling** recognizer.
A webcam feed goes through MediaPipe hand landmarks, then a scikit-learn SVM
classifies the pose as a letter. Letters build words and sentences, which are
spoken aloud with text-to-speech.

- Static signs: A-I, K-Y (no J, no Z) plus a `space` sign, classified by the SVM.
- Dynamic signs: **J** and **Z** are detected by a hand-written motion heuristic
  (`DynamicGestureTracker`), not by the model.
- UI: OpenCV window drawn by hand (no Tkinter/Qt widgets), plus a separate
  Streamlit web UI.

### Goals (in order)
1. Run well on Linux (Fedora) as a shareable showcase. **Linux only for now.**
2. Package as a ready-to-run executable for other Linux users.
3. UI revamp for the showcase: keep working features, add "Coming soon" roadmap buttons.
4. Longer term: monetization (candidate: a learner app giving feedback on signs),
   whole words and phrases, phone/browser version, speech-to-text, autocomplete.

---

## 2. Environment (VERIFIED)

| Item | Value |
|---|---|
| OS | Fedora 44, x86_64 |
| Python | 3.14.10 (system python, used to build `.venv`) |
| mediapipe | 1.3.0 (uses the **Tasks API**, `mp.solutions` is not available and not needed) |
| opencv-python | 5.1.0.95 (only ONE opencv package may be installed) |
| numpy | 2.5.5 |
| scikit-learn | 1.10.0 |
| pandas | 3.1.2 |
| pyttsx3 | 2.99 |
| pillow | 13.0.0 |
| streamlit | 1.68.0 |
| Camera | `/dev/video0` is the real camera (`/dev/video1` is a metadata node) |
| System packages | `espeak-ng` (TTS backend), `v4l-utils` (optional, camera diagnostics) |

### Set up from scratch
```bash
sudo dnf install espeak-ng v4l-utils
cd ~/Desktop/Padhai/Projects/SignLang-main
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
If mediapipe will not install on a newer Python, create the venv with Python 3.12
instead: `uv venv --python 3.12 .venv`.

---

## 3. File map

| File | Role | Ships in app? |
|---|---|---|
| `inference_tts.py` | **Main app.** OpenCV HUD, TTS worker thread, J/Z tracker, debounce logic. Also imported by `app_streamlit.py`. | Yes |
| `asl_model.p` | Trained SVC (pickle). | Yes |
| `hand_landmarker.task` | MediaPipe hand landmark model (7.5 MB). | Yes |
| `app_streamlit.py` | Streamlit web UI (live camera, snapshot, reference guide). Imports from `inference_tts`, so it must stay beside it. | No (separate track) |
| `.streamlit/config.toml` | Streamlit server settings. | With Streamlit only |
| `training/train.py` | Reads CSV, trains SVC, writes `asl_model.p`. | Training only |
| `training/collect_data.py` | Records landmarks per letter into the CSV (200 frames per class, press R to record). | Training only |
| `training/fix_character.py` | Re-records ONE letter and replaces its rows in the CSV (edit `TARGET_LETTER` in the file). | Training only |
| `training/custom_asl_landmarks.csv` | Training data: 5,000 rows, `label` + 63 features. | Training only |
| `archive/` (`inference.py`, `temp.py`, `tempCodeRunnerFile.py`, old backups) | Old/duplicate code, mostly commented out. | No |

`inference_tts.py` is the entry point: `python inference_tts.py`.

---

## 4. How it works (READ FROM CODE)

1. **Capture**: `cv2.VideoCapture(0)`, frame is mirrored.
2. **Landmarks**: MediaPipe `HandLandmarker`, `LIVE_STREAM` mode, 1 hand,
   confidence thresholds 0.4. Results arrive via an async callback into the
   global `latest_result`.
3. **Normalization** (`normalize_landmarks`): subtract the wrist (landmark 0),
   divide by the max absolute value. Output is 21 points x (x, y, z) = **63 features**.
   This function is **duplicated** in `inference_tts.py`, `collect_data.py` and
   `fix_character.py`. The three copies must stay identical or accuracy silently drops.
4. **Classification**: `SVC(kernel='rbf', C=10, gamma='scale', random_state=42)`.
   Classes: `A B C D E F G H I K L M N O P Q R S T U V W X Y space` (25 classes).
5. **Dynamic J/Z**: `DynamicGestureTracker` watches index-tip and pinky-tip speed.
   A stroke starts when speed > 0.012 per frame, ends after 4 still frames
   (speed < 0.006), is ignored if shorter than 6 frames, and times out at 45 frames.
   On completion: pinky moves down >0.15 and left >0.1 gives **J**; index moves
   down >0.10 with horizontal travel >0.07 gives **Z**. While a stroke is active
   the static classifier is suppressed. 1.2 s cooldown between dynamic commits.
   These thresholds are hand-tuned guesses and have not been validated across users.
6. **Debounce**: a static letter registers after being held **1.0 s**.
   The `space` sign speaks the current word and adds it to the sentence;
   `space` again with no current word speaks the whole sentence.
7. **TTS**: a daemon thread reads a queue and creates a fresh `pyttsx3` engine
   per utterance (rate 100). On Linux this uses espeak-ng.
8. **Keyboard**: `q` quit, `c` backspace, `Shift+C` clear word and sentence.

---

## 5. Model and data

- Data: 5,000 rows. Looks like 25 classes x 200 frames each (collector records
  200 frames per class). Unknown: how many people/lighting conditions/hands
  were recorded. Probably one person, which is a generalization risk.
- `asl_model.p` was **retrained on 2026-12-10 with scikit-learn 1.10.0** (VERIFIED).
  It loads with no version warning. (The previous model came from 1.9.0.)
- Train: `python training/train.py` (80/20 random stratified split; prints accuracy
  and a per-class report; writes `asl_model.p` to the project root).
  `train.py` now finds its files relative to itself and trains on a numpy array,
  so the per-frame "feature names" warning is gone.
- **Result (VERIFIED): 99.80% test accuracy** (1,000 test rows; weakest classes
  D, V at 0.97 recall, K, O at 0.98 precision).
- **Caveat:** this number is probably optimistic. The data is ~200 consecutive
  webcam frames per letter, so near-identical frames land in both train and test
  sets. Real-world accuracy with another person, lighting or camera will likely be
  lower. A fresh recording session kept only for testing is needed to measure it.
- A pickle is only safe to load on the scikit-learn version that wrote it.
  Retrain and rebuild whenever scikit-learn changes.

---

## 6. Linux changes already made (VERIFIED working)

All applied to `inference_tts.py` only:
- `import pythoncom` and its `CoInitialize()/CoUninitialize()` calls are now
  guarded by `if sys.platform == 'win32':` (pythoncom is Windows-only).
- Voice selection: Windows picks `voices[4]`; Linux picks an English espeak voice.
- `cv2.VideoCapture(1)` changed to `cv2.VideoCapture(0)`.
- Backup of the pre-patch file: `inference_tts.orig`.

---

## 7. Known issues (open)

| # | Issue | Where | Severity |
|---|---|---|---|
| 1 | `requirements.txt` is stale: lists mediapipe 0.10.14, numpy 1.26.4, opencv-python-headless; **missing scikit-learn, pandas, pyttsx3**. Replace with the file shipped alongside this one. | `requirements.txt` | High |
| 2 | `.python-version` says 3.11 but the working venv is 3.14. Update or remove. | `.python-version` | Low |
| 3 | Streamlit camera code is Windows-specific: uses `CAP_DSHOW`/`CAP_MSMF`, default camera index 1. Needs `CAP_V4L2`/`CAP_ANY` and default 0. | `app_streamlit.py` `open_robust_camera`, sidebar | High for Streamlit |
| 4 | Streamlit tab 3 runs `run_translation_system()` (an OpenCV window) in a background thread. `cv2.imshow` off the main thread is unreliable on Linux. | `app_streamlit.py` | Medium |
| 5 | Snapshot tab scales landmark **y by image width** (`lm.y * w_img`), so skeleton overlay is misplaced on non-square images. Should be `h_img`. | `app_streamlit.py` ~line 881 | Medium |
| 6 | `fix_character.py` still uses `VideoCapture(1)`. Change to 0. | `fix_character.py` | Low |
| 7 | `normalize_landmarks` duplicated three times. Move to one shared module. | 3 files | Medium |
| 8 | `train.py`, `collect_data.py`, `fix_character.py` use relative paths (CSV, model, `.task`), so they only work when run from the folder holding those files. | training scripts | Medium (matters once files move) |
| 9 | HUD hint says `'space' = speak word` but space is a *sign*, not a key. | `draw_hud` | Cosmetic |
| 10 | `README.md` is UTF-16 encoded and contains a Windows path. Rewrite. | `README.md` | Low |
| 11 | Model and `.task` are loaded by relative path; must run from project root. Needs a `resource_path()` helper before PyInstaller. | `inference_tts.py`, `app_streamlit.py` | High for build |
| 12 | Importing `inference_tts` starts the TTS thread at import time (side effect). | `inference_tts.py` | Low |
| 13 | After each spoken item the console prints a harmless `pyttsx3 ... ReferenceError: weakly-referenced object no longer exists` (likely from `del engine` right after `runAndWait()`). Speech still works. | `tts_worker` | Cosmetic |
| 14 | `collect_data.py` opens the CSV in write mode, so running it **erases the whole dataset**. Back up the CSV first. | `training/collect_data.py` | High if run by accident |

---

## 8. Packaging plan (PLANNED / UNTESTED)

- Tool: PyInstaller, start with `--onedir` for debugging, `--onefile` later.
- Package `inference_tts.py` only. Streamlit is awkward to freeze; keep it as a
  separate "run from source" demo.
- Needs: a `resource_path()` helper (uses `sys._MEIPASS` when frozen) for
  `asl_model.p` and `hand_landmarker.task`; `--add-data` for both files;
  `--collect-all mediapipe` (or `--collect-data mediapipe`) to pull MediaPipe's
  data files.
- **glibc risk:** a binary built on Fedora 44 (glibc 2.43) will generally **not
  run on older distros** (for example Ubuntu 24.04 has glibc 2.39). Either
  target Fedora 44+ only, or build inside a container of an older distro, or
  consider an AppImage/Flatpak.
- **espeak-ng is a system dependency** and is not bundled by PyInstaller. Users
  must have it installed (or we bundle/replace the TTS backend).
- Rebuild after every code or model change, and test on a second machine.

---

## 9. Roadmap (ordered)

1. ~~Retrain model on current scikit-learn; record accuracy.~~ Done (99.80%).
2. ~~Tidy folders (`training/`, `archive/`).~~ Done. Still to do: install new `requirements.txt`, rewrite README, fix `collect_data.py`/`fix_character.py` paths.
3. Move `normalize_landmarks` into one shared module.
4. Add `resource_path()`; build and test the PyInstaller `--onedir` bundle.
5. UI revamp of the OpenCV HUD with "Coming soon" buttons:
   whole words/phrases, speech-to-text (two-way conversation), word autocomplete,
   phone/browser version, learner mode.
6. Record an independent test set (different session/person/lighting) to measure real accuracy; collect more varied data (more people, lighting, hand sizes) and measure real-world accuracy.
7. Validate with ASL learners and Deaf community members before choosing a business route.
8. Later: sequence model (LSTM or transformer on landmark sequences) for dynamic signs and words.

---

## 10. Decision log

| Decision | Reason |
|---|---|
| Linux only for now | Author runs Fedora; friends/customers on Windows are out of scope for now. |
| Keep `if sys.platform == 'win32'` guards rather than deleting Windows code | Keeps the Windows path recoverable at no cost. |
| Ship the OpenCV app, not Streamlit, in the executable | Simpler to freeze; Streamlit stays a browser-demo track. |
| `--onedir` build first | Faster to debug than `--onefile`. |
| Learner app is the first monetization candidate | Needs only static-pose recognition, which already works. Whole words need a sequence model and far more data. Not yet validated with users. |
| Position as an aid, not an interpreter replacement | Fingerspelling-only recognition is not suitable for high-stakes settings such as hospitals. |

---

## 11. Quick commands

```bash
source .venv/bin/activate
python inference_tts.py                  # run the main app (from project root)
QT_QPA_PLATFORM=xcb python inference_tts.py   # if Qt complains about wayland/xcb
streamlit run app_streamlit.py           # web UI (see known issues 3-5)
python training/train.py                # retrain from training/custom_asl_landmarks.csv
espeak-ng "hello"                        # test TTS outside Python
v4l2-ctl --list-devices                  # list cameras
```

## 12. Prompt to give a new AI assistant

> Read PROJECT_CONTEXT.md first. It describes my ASL fingerspelling project
> (OpenCV + MediaPipe Tasks + scikit-learn SVC) running on Fedora. Treat items
> marked VERIFIED as true and PLANNED/UNTESTED as unproven. Before changing
> code, ask me for the specific files you need. Do not assume Windows.
