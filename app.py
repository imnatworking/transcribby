import os
import subprocess
import tempfile
import traceback

from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

# Whisper model is loaded lazily on first request, then cached in memory.
_model = None
_model_name = os.environ.get("WHISPER_MODEL", "turbo")

# Speaker diarization is optional. It only activates if HF_TOKEN is set
# and the pyannote.audio package is installed (see README).
_diarization_pipeline = None
_diarization_enabled = bool(os.environ.get("HF_TOKEN"))


def get_model():
    global _model
    if _model is None:
        import whisper  # imported here so the server still starts even if whisper isn't installed yet
        print(f"Loading Whisper model '{_model_name}'... (first run downloads it, may take a bit)")
        _model = whisper.load_model(_model_name)
        print("Model loaded.")
    return _model


def get_diarization_pipeline():
    """Loads the pyannote speaker-diarization pipeline, or returns None if not configured."""
    global _diarization_pipeline
    if not _diarization_enabled:
        return None
    if _diarization_pipeline is None:
        from pyannote.audio import Pipeline
        print("Loading speaker diarization model... (first run downloads it, may take a bit)")
        hf_token = os.environ["HF_TOKEN"]
        try:
            # pyannote.audio >= 4.0 renamed use_auth_token -> token
            _diarization_pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                token=hf_token,
            )
        except TypeError:
            # older pyannote.audio versions still expect use_auth_token
            _diarization_pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=hf_token,
            )
        print("Diarization model loaded.")
    return _diarization_pipeline


def extract_turns(diarization_output):
    """Handles both old (pyannote.audio <4.0) and new (>=4.0) output shapes."""
    # In pyannote.audio >= 4.0, the pipeline returns an object with a
    # `.speaker_diarization` attribute holding the actual annotation.
    diarization = getattr(diarization_output, "speaker_diarization", diarization_output)
    return [
        (turn.start, turn.end, speaker)
        for turn, _, speaker in diarization.itertracks(yield_label=True)
    ]


def speaker_for_segment(seg_start, seg_end, turns):
    """Finds which speaker was talking during a given time range, by majority overlap."""
    mid = (seg_start + seg_end) / 2
    for t_start, t_end, speaker in turns:
        if t_start <= mid <= t_end:
            return speaker
    # Fallback: closest turn by midpoint distance
    if not turns:
        return None
    closest = min(turns, key=lambda t: abs((t[0] + t[1]) / 2 - mid))
    return closest[2]


_NO_SPEAKER_YET = object()


def words_from_segments(segments):
    """Flattens Whisper's per-segment word timestamps into one word list.

    Requires the transcription to have been run with word_timestamps=True.
    Falls back to treating whole segments as single "words" if word-level
    timestamps aren't present (e.g. older Whisper call sites).
    """
    words = []
    for seg in segments:
        seg_words = seg.get("words")
        if seg_words:
            words.extend(seg_words)
        else:
            words.append({"word": seg["text"], "start": seg["start"], "end": seg["end"]})
    return words


def build_transcript_with_speakers(segments, turns):
    # Assign speakers per-word (not per-segment) so a speaker change that
    # happens mid-sentence doesn't get glued onto the wrong speaker's turn.
    words = words_from_segments(segments)
    lines = []
    last_speaker = _NO_SPEAKER_YET  # sentinel, distinct from any real speaker value (including None)
    for w in words:
        text = w["word"].strip()
        if not text:
            continue
        speaker = speaker_for_segment(w["start"], w["end"], turns)
        label = speaker.replace("SPEAKER_", "Speaker ") if speaker else "Speaker 1"
        if speaker != last_speaker:
            lines.append(f"\n{label}: {text}")
            last_speaker = speaker
        else:
            lines.append(text)
    return " ".join(lines).strip()


INDEX_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Transcribby</title>
<style>
  :root {
    --bg: #faf9f7;
    --panel: #ffffff;
    --ink: #1f1c18;
    --muted: #6b6459;
    --accent: #b5502a;
    --accent-soft: #f2e2d8;
    --border: #e6e1d8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: var(--bg);
    color: var(--ink);
    display: flex;
    justify-content: center;
    padding: 48px 20px;
  }
  .wrap { width: 100%; max-width: 640px; }
  h1 {
    font-size: 1.5rem;
    margin: 0 0 4px 0;
    font-weight: 650;
  }
  .subtitle {
    color: var(--muted);
    margin: 0 0 28px 0;
    font-size: 0.95rem;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 28px;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03);
  }
  #dropzone {
    border: 2px dashed var(--border);
    border-radius: 10px;
    padding: 40px 20px;
    text-align: center;
    cursor: pointer;
    transition: border-color 0.15s, background 0.15s;
  }
  #dropzone.drag {
    border-color: var(--accent);
    background: var(--accent-soft);
  }
  #dropzone p { margin: 6px 0; }
  #dropzone .main { font-weight: 600; font-size: 1.02rem; }
  #dropzone .sub { color: var(--muted); font-size: 0.85rem; }
  input[type=file] { display: none; }
  #status {
    margin-top: 18px;
    font-size: 0.9rem;
    color: var(--muted);
    display: none;
  }
  #status.active { display: block; }
  .status-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 10px;
  }
  .spinner {
    width: 16px; height: 16px;
    border: 2px solid var(--border);
    border-top-color: var(--accent);
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
    flex-shrink: 0;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
  .progress-track {
    width: 100%;
    height: 8px;
    border-radius: 6px;
    background: var(--accent-soft);
    overflow: hidden;
    position: relative;
  }
  .progress-fill {
    position: absolute;
    top: 0; left: 0; bottom: 0;
    width: 40%;
    border-radius: 6px;
    background: var(--accent);
    animation: slide 1.4s ease-in-out infinite;
  }
  @keyframes slide {
    0% { left: -40%; }
    100% { left: 100%; }
  }
  .status-meta {
    margin-top: 8px;
    font-size: 0.8rem;
    color: var(--muted);
  }
  #result {
    margin-top: 22px;
    display: none;
  }
  #result.active { display: block; }
  textarea {
    width: 100%;
    min-height: 220px;
    border-radius: 10px;
    border: 1px solid var(--border);
    padding: 14px;
    font-size: 0.92rem;
    line-height: 1.5;
    font-family: inherit;
    resize: vertical;
    background: #fffefc;
  }
  .actions {
    display: flex;
    gap: 10px;
    margin-top: 12px;
  }
  button.action {
    background: var(--accent);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 9px 16px;
    font-size: 0.88rem;
    cursor: pointer;
    font-weight: 550;
  }
  button.action.secondary {
    background: transparent;
    color: var(--accent);
    border: 1px solid var(--accent);
  }
  button.action:hover { opacity: 0.9; }
  #error {
    margin-top: 16px;
    color: #b3261e;
    font-size: 0.88rem;
    display: none;
  }
  .filename {
    margin-top: 10px;
    font-size: 0.85rem;
    color: var(--muted);
  }
  .badge {
    display: inline-block;
    font-size: 0.75rem;
    padding: 2px 8px;
    border-radius: 20px;
    background: var(--accent-soft);
    color: var(--accent);
    margin-top: 8px;
  }
</style>
</head>
<body>
<div class="wrap">
  <h1>Transcribby</h1>
  <p class="subtitle">Drop an audio or video file below. Everything runs on your Mac — nothing leaves your machine.</p>

  <div class="card">
    <div id="dropzone">
      <p class="main">Drag & drop a file here</p>
      <p class="sub">or click to browse (mp3, wav, m4a, mp4, mov, etc.)</p>
    </div>
    <input type="file" id="fileInput" accept="audio/*,video/*">
    <div class="filename" id="filename"></div>

    <div id="speakerCountRow" style="display:none; margin-top:12px;">
      <label for="numSpeakers" style="font-size:0.85rem; color:var(--muted);">
        Number of speakers (optional, improves accuracy):
      </label>
      <input type="number" id="numSpeakers" min="1" max="20"
             style="width:56px; margin-left:8px; padding:4px 8px; border:1px solid var(--border); border-radius:6px; font-family:inherit;">
    </div>

    <div id="status">
      <div class="status-row">
        <div class="spinner"></div>
        <span id="statusText">Uploading...</span>
      </div>
      <div class="progress-track">
        <div class="progress-fill"></div>
      </div>
      <div class="status-meta" id="statusMeta"></div>
    </div>

    <div id="error"></div>

    <div id="result">
      <span class="badge" id="speakerBadge" style="display:none;">Speakers identified</span>
      <textarea id="transcriptText" readonly></textarea>
      <div class="actions">
        <button class="action" id="copyBtn">Copy text</button>
        <button class="action secondary" id="downloadBtn">Download .txt</button>
        <button class="action secondary" id="resetBtn">Transcribe another</button>
      </div>
    </div>
  </div>
</div>

<script>
const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const statusEl = document.getElementById('status');
const statusText = document.getElementById('statusText');
const statusMeta = document.getElementById('statusMeta');
const resultEl = document.getElementById('result');
const transcriptText = document.getElementById('transcriptText');
const errorEl = document.getElementById('error');
const filenameEl = document.getElementById('filename');

let diarizationEnabled = false;
let currentFilename = 'transcript.txt';
fetch('/status').then(r => r.json()).then(d => {
  diarizationEnabled = d.diarization_enabled;
  document.getElementById('speakerCountRow').style.display = diarizationEnabled ? 'block' : 'none';
});

dropzone.addEventListener('click', () => fileInput.click());

['dragenter', 'dragover'].forEach(evt =>
  dropzone.addEventListener(evt, e => {
    e.preventDefault();
    dropzone.classList.add('drag');
  })
);
['dragleave', 'drop'].forEach(evt =>
  dropzone.addEventListener(evt, e => {
    e.preventDefault();
    dropzone.classList.remove('drag');
  })
);
dropzone.addEventListener('drop', e => {
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});
fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) handleFile(fileInput.files[0]);
});

function formatSeconds(s) {
  const m = Math.floor(s / 60);
  const sec = Math.floor(s % 60);
  return `${m}:${sec.toString().padStart(2, '0')}`;
}

function getAudioDuration(file) {
  return new Promise(resolve => {
    const url = URL.createObjectURL(file);
    const media = document.createElement(file.type.startsWith('video') ? 'video' : 'audio');
    media.preload = 'metadata';
    media.src = url;
    media.onloadedmetadata = () => {
      URL.revokeObjectURL(url);
      resolve(isFinite(media.duration) ? media.duration : null);
    };
    media.onerror = () => resolve(null);
  });
}

async function handleFile(file) {
  errorEl.style.display = 'none';
  resultEl.classList.remove('active');
  filenameEl.textContent = file.name;
  statusEl.classList.add('active');
  statusText.textContent = 'Uploading...';
  statusMeta.textContent = '';

  const duration = await getAudioDuration(file);
  const durationLabel = duration ? `Audio length: ${formatSeconds(duration)}. ` : '';

  const startTime = Date.now();
  const timer = setInterval(() => {
    const elapsed = Math.floor((Date.now() - startTime) / 1000);
    statusText.textContent = diarizationEnabled
      ? 'Transcribing and identifying speakers...'
      : 'Transcribing...';
    statusMeta.textContent = `${durationLabel}Elapsed: ${formatSeconds(elapsed)}. Longer files and speaker detection take more time.`;
  }, 1000);

  const formData = new FormData();
  formData.append('file', file);
  if (diarizationEnabled) {
    const numSpeakers = document.getElementById('numSpeakers').value;
    if (numSpeakers) formData.append('num_speakers', numSpeakers);
  }

  try {
    const res = await fetch('/transcribe', { method: 'POST', body: formData });
    const data = await res.json();
    clearInterval(timer);
    statusEl.classList.remove('active');
    if (!res.ok) {
      errorEl.textContent = data.error || 'Something went wrong.';
      errorEl.style.display = 'block';
      return;
    }
    transcriptText.value = data.text.trim();
    currentFilename = data.filename || 'transcript.txt';
    resultEl.classList.add('active');
    document.getElementById('speakerBadge').style.display = data.diarized ? 'inline-block' : 'none';
  } catch (err) {
    clearInterval(timer);
    statusEl.classList.remove('active');
    errorEl.textContent = 'Could not reach the local server. Is app.py still running in Terminal?';
    errorEl.style.display = 'block';
  }
}

document.getElementById('copyBtn').addEventListener('click', () => {
  navigator.clipboard.writeText(transcriptText.value);
});
document.getElementById('downloadBtn').addEventListener('click', () => {
  const blob = new Blob([transcriptText.value], { type: 'text/plain' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = currentFilename;
  a.click();
  URL.revokeObjectURL(url);
});
document.getElementById('resetBtn').addEventListener('click', () => {
  resultEl.classList.remove('active');
  filenameEl.textContent = '';
  fileInput.value = '';
});
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(INDEX_HTML)


@app.route("/transcribe", methods=["POST"])
def transcribe():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    uploaded = request.files["file"]
    base_name = os.path.splitext(uploaded.filename)[0] or "transcript"
    suffix = os.path.splitext(uploaded.filename)[1] or ".mp3"
    out_filename = f"{base_name}.txt"

    num_speakers = request.form.get("num_speakers", type=int)
    if num_speakers is not None and num_speakers < 1:
        num_speakers = None

    tmp_path = None
    wav_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            uploaded.save(tmp.name)
            tmp_path = tmp.name

        model = get_model()
        # word_timestamps gives per-word start/end times, which lets us
        # assign speakers word-by-word instead of whole-sentence-by-sentence
        # (much more accurate when a speaker change happens mid-sentence).
        result = model.transcribe(tmp_path, word_timestamps=True)

        diarize_pipeline = get_diarization_pipeline()
        if diarize_pipeline is not None:
            # pyannote reads audio via soundfile/libsndfile, which can't
            # decode some containers (e.g. m4a/AAC) that Whisper handles
            # fine via its own internal ffmpeg call. Convert to a plain
            # 16kHz mono WAV first, which soundfile can always read.
            wav_path = tmp_path + ".diarize.wav"
            subprocess.run(
                ["ffmpeg", "-y", "-i", tmp_path, "-ar", "16000", "-ac", "1", wav_path],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            diarize_kwargs = {}
            if num_speakers:
                # Knowing the exact speaker count is the single biggest
                # accuracy lever for pyannote's clustering step.
                diarize_kwargs["num_speakers"] = num_speakers
            diarization_output = diarize_pipeline(wav_path, **diarize_kwargs)
            turns = extract_turns(diarization_output)
            print(f"Diarization detected {len(turns)} speaker turn(s).")
            if turns:
                text = build_transcript_with_speakers(result["segments"], turns)
                return jsonify({"text": text, "diarized": True, "filename": out_filename})
            else:
                print("No speaker turns detected — falling back to plain transcript.")
                return jsonify({"text": result["text"], "diarized": False, "filename": out_filename})

        return jsonify({"text": result["text"], "diarized": False, "filename": out_filename})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
        if wav_path and os.path.exists(wav_path):
            os.remove(wav_path)


@app.route("/status")
def status():
    return jsonify({"diarization_enabled": _diarization_enabled})


if __name__ == "__main__":
    print(f"\nStarting Transcribby at http://127.0.0.1:5005  (model: {_model_name})")
    print("Press Ctrl+C to stop.\n")
    app.run(host="127.0.0.1", port=5005, debug=False)
