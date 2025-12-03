"""
Deployed-friendly PDF/Text summarizer using an external model API (Gemini-compatible).

Requirements:
- Environment variable: GEMINI_API_KEY
- Packages: Flask, PyPDF2, google-generativeai
  Install with: pip install Flask PyPDF2 google-generativeai

Notes:
- Binds to 0.0.0.0 for hosting; default port 5000 (override with PORT env).
- Upload size limited to 10 MB; only PDFs are accepted for file uploads.
- UI avoids the word "Gemini" but the backend still uses that API.
"""

from __future__ import annotations

import os
from typing import Optional

from flask import Flask, render_template_string, request

try:
    from PyPDF2 import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None  # type: ignore

try:
    import google.generativeai as genai  # type: ignore
except ImportError:  # pragma: no cover
    genai = None


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB uploads

MAX_INPUT_CHARS = 12000
MODEL_FALLBACKS = [
    "models/gemini-1.5-flash",
    "models/gemini-1.5-flash-001",
    "models/gemini-pro",
    "gemini-1.5-flash",
    "gemini-1.5-flash-001",
    "gemini-pro",
]


HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Summeries</title>
  <style>
    :root {
      --bg: #050a12;
      --panel: #0d1522;
      --panel-2: #0f1a2c;
      --border: #1f2d45;
      --text: #e9eef7;
      --muted: #9fb1c7;
      --accent: #f97316;
      --accent-2: #22d3ee;
      --card: rgba(255, 255, 255, 0.03);
      --glow: rgba(249, 115, 22, 0.22);
      --glow-2: rgba(34, 211, 238, 0.18);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
      background:
        radial-gradient(circle at 18% 22%, var(--glow), transparent 32%),
        radial-gradient(circle at 82% 8%, var(--glow-2), transparent 26%),
        linear-gradient(135deg, #070c16 0%, #0a1220 45%, #070c16 100%);
      color: var(--text);
      min-height: 100vh;
      padding: 24px;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .shell {
      width: min(980px, 100%);
      background: linear-gradient(145deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01)) padding-box,
                  radial-gradient(circle at 10% 10%, rgba(255,255,255,0.05), transparent 32%),
                  var(--panel) border-box;
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 24px;
      box-shadow:
        0 24px 70px rgba(0,0,0,0.45),
        0 0 0 1px rgba(255,255,255,0.02);
    }
    .hero {
      display: grid;
      gap: 6px;
      margin-bottom: 18px;
    }
    .eyebrow {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 10px;
      border-radius: 999px;
      background: rgba(34, 211, 238, 0.12);
      color: #8de9ff;
      font-weight: 700;
      width: fit-content;
      letter-spacing: 0.02em;
    }
    h1 { margin: 0; font-size: 28px; letter-spacing: -0.01em; }
    p.sub { margin: 0; color: var(--muted); max-width: 720px; }
    form { display: grid; gap: 14px; }
    label { color: var(--muted); font-weight: 600; font-size: 13px; }
    textarea, input[type="file"] {
      width: 100%;
      padding: 12px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--text);
    }
    textarea { min-height: 180px; resize: vertical; }
    select {
      width: 100%;
      padding: 10px 12px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: #e8eef8;
      color: #0a0f18;
      height: 44px;
    }
    textarea:focus, input[type="file"]:focus, select:focus {
      outline: 1px solid var(--accent-2);
      box-shadow: 0 0 0 2px rgba(34, 211, 238, 0.2);
    }
    .hint { color: var(--muted); font-size: 12px; }
    .row { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; }
    .mode-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 12px;
    }
    .mode-card {
      background: linear-gradient(160deg, rgba(249,115,22,0.06), rgba(34,211,238,0.06));
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px;
      color: var(--text);
      cursor: pointer;
      text-align: left;
      transition: border-color 0.15s ease, transform 0.15s ease, box-shadow 0.15s ease;
    }
    .mode-card .title { font-weight: 700; margin-bottom: 6px; }
    .mode-card .desc { color: var(--muted); font-size: 13px; margin: 0; }
    .mode-card.active {
      border-color: var(--accent-2);
      box-shadow: 0 12px 30px rgba(34,211,238,0.18);
      transform: translateY(-2px);
    }
    .panel {
      background: linear-gradient(145deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px;
    }
    .panel h3 { margin: 0 0 8px; font-size: 16px; }
    .options {
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
    }
    .option-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--text);
      border-radius: 999px;
      padding: 8px 12px;
    }
    .btn {
      justify-self: start;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      border: none;
      color: #0a0f18;
      font-weight: 700;
      padding: 12px 18px;
      border-radius: 12px;
      cursor: pointer;
      box-shadow:
        0 16px 40px rgba(34, 211, 238, 0.25),
        0 6px 20px rgba(249, 115, 22, 0.25);
    }
    .btn.secondary {
      background: transparent;
      border: 1px solid var(--border);
      color: var(--text);
      box-shadow: none;
    }
    .alert {
      margin-top: 6px;
      padding: 12px 14px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: rgba(249, 115, 22, 0.08);
      color: #ffb089;
    }
    .card {
      margin-top: 12px;
      padding: 14px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: var(--panel-2);
    }
    pre {
      white-space: pre-wrap;
      margin: 0;
      font-family: "Cascadia Code", "Consolas", monospace;
      color: var(--text);
    }
    .muted { color: var(--muted); font-size: 13px; }
    .hidden { display: none; }
    .dropzone {
      border: 1px dashed var(--border);
      border-radius: 12px;
      padding: 18px;
      text-align: center;
      color: var(--muted);
      background: var(--card);
      transition: border-color 0.15s ease, background 0.15s ease;
      cursor: pointer;
    }
    .dropzone.dragover {
      border-color: var(--accent-2);
      background: rgba(34, 211, 238, 0.08);
      color: var(--text);
    }
  </style>
</head>
<body>
  <div class="shell">
    <div class="hero">
      <div class="eyebrow">API-driven - deployable</div>
      <h1>Summeries powered by AI</h1>
      <p class="sub">Pick text or PDF, drag-and-drop your file, and choose bullets or a paragraph. Text is sent to the model; uploads stay on your machine except for extracted text.</p>
    </div>
    <form method="post" enctype="multipart/form-data">
      <input type="hidden" name="mode" id="mode-field" value="{{ mode }}">
      <div class="mode-grid">
        <button type="button" class="mode-card" data-mode="text">
          <div class="title">Summarize text</div>
          <p class="desc">Paste text, then choose bullet points or a tight paragraph.</p>
        </button>
        <button type="button" class="mode-card" data-mode="pdf">
          <div class="title">Summarize PDF</div>
          <p class="desc">Drop a PDF or browse to upload. Extracts text locally before sending.</p>
        </button>
      </div>

      <div id="text-panel" class="panel">
        <h3>Text input</h3>
        <textarea id="text" name="text" placeholder="Paste text to summarize...">{{ text_value }}</textarea>
        <div class="hint">Pasted text is sent to the model API. PDF uploads are read locally; only extracted text is sent.</div>
      </div>

      <div id="pdf-panel" class="panel hidden">
        <h3>PDF upload</h3>
        <div id="dropzone" class="dropzone">
          <div>Drop your PDF here or click to browse</div>
          <div class="hint" id="file-name">Accepted: .pdf</div>
        </div>
        <input type="file" id="file" name="file" accept=".pdf" class="hidden" />
      </div>

      <div class="panel">
        <h3>Summary style</h3>
        <div class="options">
          <label class="option-pill">
            <input type="radio" name="summary_style" value="bullets" {% if summary_style == "bullets" %}checked{% endif %}>
            Bullets
          </label>
          <label class="option-pill">
            <input type="radio" name="summary_style" value="paragraph" {% if summary_style == "paragraph" %}checked{% endif %}>
            Paragraph
          </label>
          <div id="bullet-count" class="option-pill" style="display: {% if summary_style == 'bullets' %}inline-flex{% else %}none{% endif %};">
            <span>Bullet count</span>
            <select id="max_points" name="max_points">
              {% for n in [3,4,5,6,7,8,9,10] %}
                <option value="{{ n }}" {% if max_points == n %}selected{% endif %}>{{ n }}</option>
              {% endfor %}
            </select>
          </div>
          <div id="para-count" class="option-pill" style="display: {% if summary_style == 'paragraph' %}inline-flex{% else %}none{% endif %};">
            <span>Paragraph sentences</span>
            <select id="para_sentences" name="para_sentences">
              {% for n in [4,5,6,7,8,9,10] %}
                <option value="{{ n }}" {% if para_sentences == n %}selected{% endif %}>{{ n }}</option>
              {% endfor %}
            </select>
          </div>
        </div>
      </div>

      <div class="options">
        <button class="btn" type="submit">Make summary</button>
        <button class="btn secondary" type="button" id="clear-btn">Clear</button>
      </div>
    </form>

    {% if error %}
      <div class="alert">Error: {{ error }}</div>
    {% endif %}

    {% if summary %}
      <div class="card">
        <div class="muted">Source: {{ source_type }}</div>
        <pre>{{ summary }}</pre>
      </div>
    {% endif %}
  </div>

  <script>
    const modeCards = document.querySelectorAll(".mode-card");
    const modeField = document.getElementById("mode-field");
    const textPanel = document.getElementById("text-panel");
    const pdfPanel = document.getElementById("pdf-panel");
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("file");
    const fileName = document.getElementById("file-name");
    const bulletCount = document.getElementById("bullet-count");
    const paraCount = document.getElementById("para-count");
    const paraSelect = document.getElementById("para_sentences");
    const clearBtn = document.getElementById("clear-btn");
    const summaryStyleRadios = document.querySelectorAll('input[name="summary_style"]');

    function setMode(mode) {
      modeCards.forEach(card => card.classList.toggle("active", card.dataset.mode === mode));
      modeField.value = mode;
      textPanel.classList.toggle("hidden", mode === "pdf");
      pdfPanel.classList.toggle("hidden", mode === "text");
    }

    modeCards.forEach(card => card.addEventListener("click", () => setMode(card.dataset.mode)));

    function setStyle(style) {
      const showBullets = style === "bullets";
      bulletCount.style.display = showBullets ? "inline-flex" : "none";
      paraCount.style.display = showBullets ? "none" : "inline-flex";
    }

    summaryStyleRadios.forEach(r => {
      r.addEventListener("change", () => setStyle(r.value));
    });

    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("dragover", e => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", e => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        fileInput.files = e.dataTransfer.files;
        fileName.textContent = e.dataTransfer.files[0].name;
      }
    });
    fileInput.addEventListener("change", e => {
      if (e.target.files && e.target.files[0]) {
        fileName.textContent = e.target.files[0].name;
      }
    });

    clearBtn.addEventListener("click", () => {
      setMode("text");
      setStyle("bullets");
      modeField.value = "text";
      document.querySelector('input[name="summary_style"][value="bullets"]').checked = true;
      document.getElementById("max_points").value = "{{ max_points }}";
      paraSelect.value = "{{ para_sentences }}";
      document.getElementById("text").value = "";
      fileInput.value = "";
      fileName.textContent = "Accepted: .pdf";
    });

    // Initialize state from server-provided values
    setMode("{{ mode }}");
    setStyle("{{ summary_style }}");
  </script>
</body>
</html>
"""


def _truncate_text(text: str, limit: int = MAX_INPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n\n[Truncated for length]"


def _ensure_dependencies():
    if genai is None:
        raise RuntimeError("google-generativeai is not installed. Run: pip install google-generativeai")
    if PdfReader is None:
        raise RuntimeError("PyPDF2 is not installed. Run: pip install PyPDF2")


def _model_candidates(env_model: Optional[str]) -> list[str]:
    names: list[str] = []
    if env_model:
        names.append(env_model)
    try:
        for m in genai.list_models():
            methods = getattr(m, "supported_generation_methods", []) or []
            if "generateContent" in methods or "generate_content" in methods:
                name = getattr(m, "name", "")
                if name:
                    names.append(name)
    except Exception:
        pass
    names.extend(MODEL_FALLBACKS)
    # Deduplicate preserving order
    seen = set()
    unique: list[str] = []
    for n in names:
        if n and n not in seen:
            unique.append(n)
            seen.add(n)
    return unique


def extract_pdf_text(file_storage) -> str:
    if PdfReader is None:
        raise RuntimeError("PyPDF2 is not installed. Run: pip install PyPDF2")
    file_storage.stream.seek(0)
    reader = PdfReader(file_storage.stream)
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    full_text = "\n\n".join(pages).strip()
    if not full_text:
        raise ValueError("No extractable text found in the PDF.")
    return full_text


def summarize_with_model(
    content: str, style: str = "bullets", max_points: int = 5, para_sentences: int = 6
) -> str:
    _ensure_dependencies()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set the API key environment variable (GEMINI_API_KEY).")

    genai.configure(api_key=api_key)
    candidates = _model_candidates(os.environ.get("GEMINI_MODEL"))

    style = "paragraph" if style == "paragraph" else "bullets"
    constraint = (
        f"Limit bullets to at most {max_points}."
        if style == "bullets"
        else f"Write about {para_sentences} sentences (+/- 1) in total."
    )
    prompt = (
        "Summarize the following document.\n"
        f"Style: {'Concise bullet points, each starting with a dash' if style == 'bullets' else 'Tight paragraph'}.\n"
        f"{constraint}\n"
        "Focus on core facts and main ideas. Avoid fluff."
    )

    truncated = _truncate_text(content.strip())
    errors = []
    for name in candidates:
        try:
            model = genai.GenerativeModel(name)
            response = model.generate_content(
                [prompt, truncated],
                generation_config={"temperature": 0.3},
            )
            text = getattr(response, "text", "") if response else ""
            if text:
                return text.strip()
            errors.append(f"{name}: empty response")
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            continue

    joined = "; ".join(errors) if errors else "No models attempted."
    raise RuntimeError(f"Failed to generate with the model API. Tried: {joined}")


def _get_max_points(raw: Optional[str]) -> int:
    try:
        val = int(raw)
        return max(3, min(val, 12))
    except (TypeError, ValueError):
        return 5


def _get_para_sentences(raw: Optional[str]) -> int:
    try:
        val = int(raw)
        return max(4, min(val, 10))
    except (TypeError, ValueError):
        return 6


@app.route("/", methods=["GET", "POST"])
def home():
    summary = None
    error = None
    source_type = None
    text_value = ""
    mode = (request.form.get("mode") or "text").lower() if request.method == "POST" else "text"
    if mode not in {"text", "pdf"}:
        mode = "text"
    summary_style = (request.form.get("summary_style") or "bullets").lower()
    if summary_style not in {"bullets", "paragraph"}:
        summary_style = "bullets"
    max_points = _get_max_points(request.form.get("max_points")) if request.method == "POST" else 5
    para_sentences = _get_para_sentences(request.form.get("para_sentences")) if request.method == "POST" else 6

    if request.method == "POST":
        uploaded = request.files.get("file")
        text_value = (request.form.get("text") or "").strip()

        content: Optional[str] = None
        if mode == "pdf":
            if uploaded and uploaded.filename:
                if not uploaded.filename.lower().endswith(".pdf"):
                    error = "Only PDF uploads are accepted."
                else:
                    try:
                        content = extract_pdf_text(uploaded)
                        source_type = f"PDF: {uploaded.filename}"
                    except Exception as exc:
                        error = f"Failed to read PDF: {exc}"
            else:
                error = "Drop a PDF or choose a file."
        else:
            if text_value:
                content = text_value
                source_type = "Text input"
            else:
                error = "Paste some text to summarize."

        if content and not error:
            try:
                summary = summarize_with_model(
                    content,
                    style=summary_style,
                    max_points=max_points,
                    para_sentences=para_sentences,
                )
            except Exception as exc:
                error = str(exc)

    return render_template_string(
        HTML,
        summary=summary,
        error=error,
        text_value=text_value,
        source_type=source_type or "N/A",
        max_points=max_points,
        para_sentences=para_sentences,
        mode=mode,
        summary_style=summary_style,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=True)
