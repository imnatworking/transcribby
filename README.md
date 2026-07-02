# Transcribby

A tiny local website (running on your own Mac) for drag-and-drop audio/video
transcription using OpenAI's Whisper. Nothing is uploaded anywhere — the
Flask server runs on 127.0.0.1 (your machine only) and processes files locally.

## One-time setup

1. Open Terminal and go into this folder:
   ```
   cd path/to/transcribby
   ```
   (replace `path/to/` with wherever you saved/unzipped this folder — e.g. `~/Downloads/transcribby`)

2. Activate the same virtual environment you already created for Whisper:
   ```
   source ~/whisper-env/bin/activate
   ```
   If you haven't set that up yet, first run:
   ```
   python3 -m venv ~/whisper-env
   source ~/whisper-env/bin/activate
   pip install -U openai-whisper
   ```

3. Install Flask into that same environment:
   ```
   pip install -r requirements.txt
   ```

## Running it

1. Make sure the virtual environment is active (prompt shows `(whisper-env)`):
   ```
   source ~/whisper-env/bin/activate
   ```

2. Start the server:
   ```
   python3 app.py
   ```

3. Open your browser and go to:
   ```
   http://127.0.0.1:5005
   ```

4. Drag a file onto the page, or click to browse. Wait for it to transcribe
   (longer files take longer — this runs on your CPU). You can then copy the
   text or download it as a `.txt` file.

5. When you're done, go back to Terminal and press `Ctrl+C` to stop the server.

## Speaker identification (optional)

By default the app just transcribes text. To also label who's speaking
("Speaker 1: ...", "Speaker 2: ..."), you need a free Hugging Face account
and one extra package.

1. **Create a Hugging Face account** at https://huggingface.co/join (free).

2. **Accept the model terms** — visit these two pages while logged in and
   click "Agree" on each (they're gated but free, just requires accepting
   usage terms):
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0

3. **Create an access token**: go to https://huggingface.co/settings/tokens,
   click "New token", choose "Read" access, and copy the token.

4. **Install the extra package** (with your virtual environment active):
   ```
   pip install pyannote.audio
   ```

5. **Start the server with your token set**:
   ```
   HF_TOKEN=hf_your_token_here python3 app.py
   ```

That's it — the app will detect the token automatically and start labeling
speakers. The console will show "Loading speaker diarization model..." the
first time (it downloads a small model, one-time).

If you don't set `HF_TOKEN`, the app runs exactly as before — plain
transcription, no speaker labels.

**Notes on speaker labels:** Labels are generic ("Speaker 1", "Speaker 2")
since the model doesn't know actual names — it just distinguishes voices.
Accuracy depends on audio quality and how distinct the voices are;
overlapping speech is the hardest case for any diarization tool.

## Notes

- The first transcription will download the Whisper model (a few hundred MB
  for the default "turbo" model) — this only happens once.
- If you want a different model (more accurate but slower, or faster but less
  accurate), set the `WHISPER_MODEL` environment variable before starting:
  ```
  WHISPER_MODEL=medium python3 app.py
  ```
  Options, smallest/fastest to largest/most accurate: `tiny`, `base`, `small`,
  `medium`, `large`, `turbo` (turbo is the recommended default).
- If the page says it can't reach the server, check that `python3 app.py` is
  still running in Terminal.
- To use it again later, you just need steps under "Running it" — no need to
  reinstall anything.
