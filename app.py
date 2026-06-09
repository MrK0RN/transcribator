import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from faster_whisper import WhisperModel

MODEL_SIZE = os.getenv("WHISPER_MODEL", "large-v3")
DEVICE = os.getenv("WHISPER_DEVICE", "auto")
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE", "auto")

app = FastAPI(title="Transcribator")

_model: WhisperModel | None = None


def get_model() -> WhisperModel:
    global _model
    if _model is None:
        device = DEVICE
        compute = COMPUTE_TYPE

        if device == "auto":
            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"

        if compute == "auto":
            compute = "float16" if device == "cuda" else "int8"

        print(f"Loading Whisper {MODEL_SIZE} on {device} ({compute})...")
        _model = WhisperModel(MODEL_SIZE, device=device, compute_type=compute)
        print("Model ready.")

    return _model


HTML = """<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Транскрибатор</title>
  <style>
    * { box-sizing: border-box; }
    body {
      font-family: system-ui, sans-serif;
      max-width: 640px;
      margin: 40px auto;
      padding: 0 16px;
      color: #111;
    }
    h1 { font-size: 1.5rem; margin-bottom: 0.5rem; }
    p { color: #555; margin-top: 0; }
    form { margin: 24px 0; }
    input[type="file"] { display: block; margin-bottom: 12px; }
    button {
      background: #111;
      color: #fff;
      border: none;
      padding: 10px 20px;
      border-radius: 6px;
      cursor: pointer;
      font-size: 1rem;
    }
    button:disabled { opacity: 0.5; cursor: wait; }
    #status { color: #666; margin: 12px 0; min-height: 1.2em; }
    #result {
      white-space: pre-wrap;
      background: #f4f4f4;
      padding: 16px;
      border-radius: 8px;
      min-height: 80px;
      line-height: 1.5;
    }
  </style>
</head>
<body>
  <h1>Транскрибатор</h1>
  <p>Whisper large-v3 · локально на вашем компьютере</p>

  <form id="form">
    <input type="file" id="file" accept="audio/*,video/*" required>
    <button type="submit" id="btn">Транскрибировать</button>
  </form>

  <div id="status"></div>
  <div id="result"></div>

  <script>
    const form = document.getElementById('form');
    const file = document.getElementById('file');
    const btn = document.getElementById('btn');
    const status = document.getElementById('status');
    const result = document.getElementById('result');

    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      if (!file.files[0]) return;

      btn.disabled = true;
      status.textContent = 'Загрузка и распознавание... это может занять несколько минут';
      result.textContent = '';

      const fd = new FormData();
      fd.append('file', file.files[0]);

      try {
        const res = await fetch('/transcribe', { method: 'POST', body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Ошибка');
        result.textContent = data.text || '(пусто)';
        status.textContent = `Готово · язык: ${data.language || '?'}`;
      } catch (err) {
        status.textContent = '';
        result.textContent = 'Ошибка: ' + err.message;
      } finally {
        btn.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    suffix = Path(file.filename or "audio").suffix or ".wav"
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        model = get_model()
        segments, info = model.transcribe(tmp_path, beam_size=5, vad_filter=True)

        text = " ".join(seg.text.strip() for seg in segments).strip()

        return JSONResponse(
            {
                "text": text,
                "language": info.language,
                "duration": round(info.duration, 1),
            }
        )
    except Exception as e:
        return JSONResponse({"detail": str(e)}, status_code=500)
    finally:
        if "tmp_path" in locals() and os.path.exists(tmp_path):
            os.unlink(tmp_path)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
