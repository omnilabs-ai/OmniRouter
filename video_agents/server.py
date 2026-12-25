"""Web UI + API for video agents.

Run:  python -m video_agents.cli serve --port 8000
Open: http://localhost:8000

Endpoints:
  GET  /                Web UI (Arabic + English)
  GET  /api/agents      List agents
  POST /api/generate    Generate a video {prompt, agent, ...}
  POST /api/generate-all  Generate the same prompt with several agents (كلهن معاً)
  GET  /outputs/{file}  Serve a generated file
  GET  /health          Health check
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from video_agents import VideoClient
from video_agents.providers.base import VideoProviderError
from video_agents.registry import list_agents

app = FastAPI(title="Video Studio — AI Video Agents", version="1.0.0")

OUTPUTS_DIR = Path("outputs")
OUTPUTS_DIR.mkdir(exist_ok=True)


class GenerateIn(BaseModel):
    prompt: str = Field(..., min_length=1)
    agent: str = "demo"
    model: str | None = None
    duration_seconds: int = Field(default=5, ge=1, le=30)
    aspect_ratio: str = "16:9"
    negative_prompt: str | None = None
    seed: int | None = None
    image_url: str | None = None


class BatchIn(BaseModel):
    prompt: str = Field(..., min_length=1)
    agents: list[str] | None = None
    free_only: bool = False
    model: str | None = None
    duration_seconds: int = Field(default=5, ge=1, le=30)
    aspect_ratio: str = "16:9"
    negative_prompt: str | None = None
    seed: int | None = None
    image_url: str | None = None


@app.get("/health")
async def health():
    return {"status": "ok", "agents": [a.name for a in list_agents()]}


@app.get("/api/agents")
async def agents():
    return [a.model_dump() for a in list_agents()]


@app.post("/api/generate")
async def generate(body: GenerateIn):
    client = VideoClient()
    try:
        result = await client.generate_async(
            body.prompt,
            agent=body.agent,
            model=body.model,
            duration_seconds=body.duration_seconds,
            aspect_ratio=body.aspect_ratio,
            negative_prompt=body.negative_prompt,
            seed=body.seed,
            image_url=body.image_url,
            output_dir=str(OUTPUTS_DIR),
        )
    except VideoProviderError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e))

    filename = Path(result.local_path).name if result.local_path else ""
    return {
        "video_url": f"/outputs/{filename}" if filename else result.video_url,
        "local_path": result.local_path,
        "model": result.model,
        "agent": result.agent,
        "status": result.status.value,
        "format": result.format,
        "prompt": result.prompt,
    }


@app.post("/api/generate-all")
async def generate_all(body: BatchIn):
    client = VideoClient()
    results = await client.batch_async(
        body.prompt,
        agents=body.agents,
        free_only=body.free_only,
        model=body.model,
        duration_seconds=body.duration_seconds,
        aspect_ratio=body.aspect_ratio,
        negative_prompt=body.negative_prompt,
        seed=body.seed,
        image_url=body.image_url,
        output_dir=str(OUTPUTS_DIR),
    )
    ok = sum(1 for r in results if r["ok"])
    return {
        "prompt": body.prompt,
        "summary": {"total": len(results), "ok": ok, "failed": len(results) - ok},
        "results": [
            {
                **r,
                "video_url": f"/outputs/{Path(r['local_path']).name}" if r.get("local_path") else r.get("video_url"),
            }
            for r in results
        ],
    }


@app.get("/outputs/{filename}")
async def serve_output(filename: str):
    # Prevent path traversal
    safe = Path(filename).name
    path = OUTPUTS_DIR / safe
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    media = {
        ".mp4": "video/mp4",
        ".gif": "image/gif",
        ".webm": "video/webm",
        ".mov": "video/quicktime",
    }.get(path.suffix.lower(), "application/octet-stream")
    return FileResponse(path, media_type=media)


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Video Studio — استوديو الفيديو بالذكاء الاصطناعي</title>
<style>
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, 'Segoe UI', Tahoma, Arial, sans-serif; background:#0b0b14; color:#f1f1f6; min-height:100vh; }
  header { padding:28px 20px 8px; text-align:center; }
  h1 { margin:0; font-size:clamp(26px,4vw,42px); background:linear-gradient(90deg,#a78bfa,#f472b6,#fbbf24); -webkit-background-clip:text; background-clip:text; color:transparent; }
  .sub { color:#9a9ab0; margin-top:8px; font-size:15px; }
  main { max-width:980px; margin:0 auto; padding:20px; display:grid; gap:18px; }
  .card { background:#151524; border:1px solid #26263a; border-radius:16px; padding:20px; }
  label { display:block; font-weight:600; margin:14px 0 6px; font-size:14px; color:#c9c9dc; }
  textarea, select, input { width:100%; background:#0e0e1a; color:#fff; border:1px solid #33334d; border-radius:10px; padding:12px; font-size:15px; }
  textarea { min-height:90px; resize:vertical; }
  .row { display:grid; grid-template-columns:1fr 1fr 1fr; gap:12px; }
  @media (max-width:640px){ .row{grid-template-columns:1fr;} }
  button { margin-top:18px; width:100%; padding:15px; font-size:17px; font-weight:700; border:none; border-radius:12px; cursor:pointer; color:#111; background:linear-gradient(90deg,#a78bfa,#f472b6); }
  button:disabled { opacity:.55; cursor:wait; }
  .hint { color:#8a8aa0; font-size:13px; margin-top:8px; }
  #preview { display:none; text-align:center; }
  #preview video, #preview img { max-width:100%; border-radius:12px; background:#000; }
  #status { margin-top:12px; color:#fbbf24; font-size:14px; min-height:20px; }
  #error { color:#f87171; font-size:14px; margin-top:8px; white-space:pre-wrap; }
  .agents { display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:10px; margin-top:10px; }
  .agent { border:1px solid #33334d; border-radius:12px; padding:12px; cursor:pointer; text-align:center; }
  .agent.sel { border-color:#a78bfa; background:#1d1d33; }
  .agent b { display:block; font-size:15px; }
  .agent span { font-size:12px; color:#9a9ab0; }
  .gallery { display:grid; grid-template-columns:repeat(auto-fill,minmax(200px,1fr)); gap:12px; }
  .gallery video, .gallery img { width:100%; border-radius:10px; background:#000; }
  .chip { display:inline-block; font-size:11px; padding:2px 8px; border-radius:999px; background:#22c55e22; color:#4ade80; border:1px solid #22c55e44; margin-top:4px; }
  .chip.key { background:#eab30822; color:#fbbf24; border-color:#eab30844; }
  .batch-btn { background:linear-gradient(90deg,#34d399,#a78bfa); margin-top:10px; }
  .batch-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(240px,1fr)); gap:12px; }
  .batch-card { border:1px solid #26263a; border-radius:12px; padding:12px; background:#10101d; }
  .batch-card.ok { border-color:#22c55e66; }
  .batch-card.fail { border-color:#ef444466; }
  .batch-card b { font-size:15px; }
  .batch-card .sub { font-size:12px; color:#9a9ab0; margin-top:4px; word-break:break-all; }
  .batch-card img, .batch-card video { width:100%; border-radius:10px; background:#000; margin-top:8px; }
  .free-title { color:#4ade80; font-weight:700; }
</style>
</head>
<body>
<header>
  <h1>🎬 Video Studio</h1>
  <div class="sub">استوديو الفيديو بالذكاء الاصطناعي — اكتب وصف، اختار وكيل، وسوّي فيديو رائع</div>
</header>
<main>
  <section class="card">
    <label>١) اختار الوكيل (Agent)</label>
    <div class="agents" id="agents"></div>
    <div class="hint free-title">الوكلاء المجانيون (بدون مفتاح): demo · local — البقية تحتاج مفتاح مجاني/مدفوع</div>
    <div class="hint" id="agentHint"></div>

    <label>٢) اكتب وصف الفيديو (Prompt)</label>
    <textarea id="prompt" placeholder="مثال: لقطة سينمائية بطائرة درون فوق البصرة وقت الغروب، أضواء المدينة تنعكس على الماء..."></textarea>

    <div class="row">
      <div>
        <label>المدة (ثواني)</label>
        <input id="duration" type="number" min="1" max="30" value="5">
      </div>
      <div>
        <label>الأبعاد</label>
        <select id="ratio">
          <option value="16:9">16:9 أفقي (يوتيوب)</option>
          <option value="9:16">9:16 عمودي (تيك توك / ريلز)</option>
          <option value="1:1">1:1 مربع</option>
          <option value="4:3">4:3 كلاسيك</option>
        </select>
      </div>
      <div>
        <label>رابط صورة (اختياري — لتحويل صورة لفيديو)</label>
        <input id="imageUrl" type="url" placeholder="https://...">
      </div>
    </div>

    <button id="go">✨ سوّي الفيديو</button>
    <button id="batch" class="batch-btn">✨ كلهن معاً — سوّي الفيديو لكل الوكلاء</button>
    <div id="status"></div>
    <div id="error"></div>
  </section>

  <section class="card" id="preview">
    <label>النتيجة</label>
    <div id="player"></div>
    <div class="hint" id="meta"></div>
  </section>

  <section class="card" id="batchSection" style="display:none">
    <label>نتيجة "كلهن معاً" (كل الوكلاء)</label>
    <div id="batchMeta" class="hint"></div>
    <div class="batch-grid" id="batchResults"></div>
  </section>

  <section class="card">
    <label>فيديوهاتك</label>
    <div class="gallery" id="gallery"><span class="hint">لسا ما سويت شي — جرّب الوكيل التجريبي demo أولاً، يشتغل فوراً بدون مفتاح.</span></div>
  </section>
</main>
<script>
let selectedAgent = "demo";
let agents = [];
const $ = id => document.getElementById(id);

async function loadAgents() {
  agents = await (await fetch("/api/agents")).json();
  const box = $("agents");
  box.innerHTML = "";
  for (const a of agents) {
    const d = document.createElement("div");
    d.className = "agent" + (a.name === selectedAgent ? " sel" : "");
    const chip = a.needs_key
      ? `<span class="chip key">يحتاج مفتاح</span>`
      : `<span class="chip">مجاني</span>`;
    d.innerHTML = `<b>${a.name}</b>${chip}<span>${a.needs_key ? a.env_var : "بدون مفتاح"}</span>`;
    d.onclick = () => { selectedAgent = a.name; loadAgents(); };
    box.appendChild(d);
  }
  const cur = agents.find(a => a.name === selectedAgent);
  $("agentHint").textContent = cur ? `${cur.description} — ${cur.free_tier}` : "";
}

$("go").onclick = async () => {
  const prompt = $("prompt").value.trim();
  if (!prompt) { $("error").textContent = "اكتب وصف الفيديو أولاً."; return; }
  $("error").textContent = "";
  $("status").textContent = "⏳ جاي يولّد الفيديو... (ممكن ياخذ دقيقة أو أكثر للوكلاء الحقيقيين)";
  $("go").disabled = true;
  try {
    const res = await fetch("/api/generate", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        prompt, agent: selectedAgent,
        duration_seconds: parseInt($("duration").value || "5"),
        aspect_ratio: $("ratio").value,
        image_url: $("imageUrl").value.trim() || null,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "صار خطأ");
    $("status").textContent = "✅ خلص!";
    $("preview").style.display = "block";
    const isGif = data.format === "gif";
    $("player").innerHTML = isGif
      ? `<img src="${data.video_url}" alt="video">`
      : `<video src="${data.video_url}" controls autoplay loop playsinline></video>`;
    $("meta").textContent = `${data.agent} · ${data.model} · ${data.format} · ${data.local_path}`;
    addToGallery(data);
  } catch (e) {
    $("error").textContent = "❌ " + e.message;
    $("status").textContent = "";
  } finally {
    $("go").disabled = false;
  }
};

$("batch").onclick = async () => {
  const prompt = $("prompt").value.trim();
  if (!prompt) { $("error").textContent = "اكتب وصف الفيديو أولاً."; return; }
  $("error").textContent = "";
  $("status").textContent = "⏳ جاي يبولّغ كل الوكلاء... (الوكيل الحقيقيون ممكن ياخدوا دقيقة أو أكثر)";
  $("batch").disabled = true; $("go").disabled = true;
  try {
    const res = await fetch("/api/generate-all", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        prompt,
        duration_seconds: parseInt($("duration").value || "5"),
        aspect_ratio: $("ratio").value,
        image_url: $("imageUrl").value.trim() || null,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "صار خطأ");
    $("status").textContent = `✅ خلص — ${data.summary.ok} من ${data.summary.total} وكيل نجحوا`;
    $("batchSection").style.display = "block";
    $("batchResults").innerHTML = "";
    $("batchMeta").textContent = `${data.summary.ok} نجح · ${data.summary.failed} فشل — ${prompt.slice(0,60)}`;
    for (const r of data.results) {
      const d = document.createElement("div");
      d.className = "batch-card " + (r.ok ? "ok" : "fail");
      const body = r.ok
        ? `<b>${r.agent}</b><div class="sub">${r.format || ""} · ${r.model || ""}</div>` +
          (r.video_url ? (r.format === "gif"
            ? `<img src="${r.video_url}">`
            : `<video src="${r.video_url}" controls loop muted playsinline></video>`) : "")
        : `<b>${r.agent}</b><div class="sub">❌ ${r.error || "فشل"}</div>`;
      d.innerHTML = body;
      $("batchResults").appendChild(d);
    }
  } catch (e) {
    $("error").textContent = "❌ " + e.message;
    $("status").textContent = "";
  } finally {
    $("batch").disabled = false; $("go").disabled = false;
  }
};

function addToGallery(data) {
  const g = $("gallery");
  if (g.querySelector(".hint")) g.innerHTML = "";
  const d = document.createElement("div");
  d.innerHTML = data.format === "gif"
    ? `<img src="${data.video_url}"><div class="hint">${data.prompt.slice(0,60)}</div>`
    : `<video src="${data.video_url}" controls loop muted playsinline></video><div class="hint">${data.prompt.slice(0,60)}</div>`;
  g.prepend(d);
}

loadAgents();
</script>
</body>
</html>
"""
