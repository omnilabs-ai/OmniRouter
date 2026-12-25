# 🎬 Video Studio — AI Video Generation Agents

أضفنا ل OmniRouter نظام **وكلاء توليد فيديو بالذكاء الاصطناعي**: تكتب وصف، تختار وكيل، ويطلع لك فيديو.
النظام يشتغل على طبقتين:

1. **`video_agents/`** — حزمة مستقلة: واجهة ويب + CLI + Python API، بدون مفتاح عبر الوكيل التجريبي `demo`.
2. **`serverRouter/`** — نفس الوكلاء عبر Gateway الموجود: `POST /v1/videos/generate` و `GET /v1/models/video`.

> **جرّب فوراً بدون أي مفتاح (المجاني فوراً):**
> ```bash
> python -m video_agents.cli generate "لقطة درون فوق البصرة وقت الغروب" --agent demo --duration 3
> # وكلهن معاً (كل الوكلاء المجانيين):
> python -m video_agents.cli batch "لقطة درون فوق البصرة وقت الغروب" --free-only --duration 3
> ```

---

## 1) الوكلاء المتوفرون | Available agents

| الوكيل | الوصف | المفتاح | مجاني؟ |
|---|---|---|---|
| `demo` | فيديو متحرك محلي من الوصف — يشتغل فوراً | بدون مفتاح | ✅ دائماً |
| `fal` | مفتاح واحد لـ Kling / Veo 3 / Runway / Pika / Wan | `FAL_KEY` | رصيد مجاني عند التسجيل |
| `veo` | Google Veo 3 — أعلى جودة + صوت | `GEMINI_API_KEY` | طبقة مجانية محدودة |
| `kling` | Kling AI — جودة عالية | `KLING_API_KEY` + `KLING_SECRET_KEY` | رصيد يومي مجاني |
| `replicate` | مئات النماذج (SVD, AnimateDiff, ...) | `REPLICATE_API_TOKEN` | رصيد صغير عند التسجيل |
| `runway` | Runway Gen-4 — سينمائي | `RUNWAYML_API_SECRET` | رصيد تجريبي |
| `pika` | Pika — سريع ومسلي | `PIKA_API_KEY` | رصيد يومي |
| `sora` | OpenAI Sora — وصول محدود/بدعوات | `OPENAI_API_KEY` | بدعوات |
| `local` | ComfyUI محلي (SVD/AnimateDiff) — يحتاج GPU | بدون مفتاح | ✅ (جهازك) |

عرض القائمة من الـ CLI:
```bash
python -m video_agents.cli list
```

---

## 1.5) الأدوات المجانية (مجانية فعلاً) | Free tools that stay free

السؤال اللي يطرحه كثير: **شنو يعني مجاني داخلياً فعلياً؟**

| الوكيل | شنو يعني مجاني؟ | هل اختُبر end-to-end؟ |
|---|---|---|
| `demo` | **بدون أي مفتاح** — يرندر فيديو متحرك محليًا من الوصف. نعم، ويشتغل فوراً. | ✅ اختُبر كاملاً (GIF) |
| `local` | **بدون مفتاح** — يدعى ComfyUI على جهازك (SVD/AnimateDiff). مجاني 100% لو كان عندك GPU. بدون ComfyUI يشتغل ويرجع رسالة واضحة بدل ما ينكسر. | ✅ (يرجع خطأ واضح بدون ComfyUI) |

الوكلاء الآخرون (`fal`، `veo`، `kling`، `replicate`، `runway`، `pika`، `sora`) **يحتاجون حساب/مفتاح** — أغلبهم يقدم طبقة مجانية محدودة (رصيد عند التسجيل). هذي حقيقتها: المجاني = نستخدم محاكي demo + ComfyUI المحلي. كل الوكلاء السحابية تحتاج حساب مجاني من الجهة المقدّمة لهم.

### كلهن معاً (Batch mode) — سوّي الفيديو لكل الوكلاء

الأمر يولد الفيديو نفسه لكل الوكلاء باختيارك — ويريح النتيجةلكل وكيل (بعضهم قد يفشل بسبب مفاتيح غائبة، والآخر لا يبقى معلقاً):

```bash
# كل الوكلاء (demo يعمل؛ البقية تحتاج مفاتيح)
python -m video_agents.cli batch "لقطة درون فوق البصرة وقت الغروب" --duration 3

# المجانيون فقط (demo, local)
python -m video_agents.cli batch "لقطة درون فوق البصرة وقت الغروب" --free-only --duration 3
```

```python
from video_agents import VideoClient

client = VideoClient()
results = client.batch(
    "لقطة درون فوق البصرة وقت الغروب",
    agents=None,     # كل الوكلاء أو None=كل الوكلاء، أو قائمة مثل ["demo", "fal"]
    free_only=True,  # -> demo + local فقط
    duration_seconds=3,
)
for r in results:
    print(r["agent"], "✅" if r["ok"] else "❌", r["local_path"] or r["error"])
```

الواجهة الويب فيها زر **«كلهن معاً»** — سوّي الفيديو لكل الوكلاء دفعة واحدة، وتظهر النتائج في شبكة مع الحالة (✅/❌) وخطأ الوكيل الفاشل.

---

## 2) الاستخدام السريع | Quick start

### أ) واجهة الويب (الأسهل)
```bash
python -m video_agents.cli serve --port 8000
# افتح http://localhost:8000
```
واجهة عربية/إنجليزية: تختار الوكيل، تكتب الوصف، تختار المدة والأبعاد (أفقي 16:9 لليوتيوب، عمودي 9:16 لتيك توك/ريلز)، وتضغط «سوّي الفيديو» — أو زر «كلهن معاً» لتشغيل الفيديو مع كل الوكلاء دفعة واحدة.

### ب) من سطر الأوامر
```bash
python -m video_agents.cli list

python -m video_agents.cli generate "a cat surfing a wave" --agent demo --duration 5 --ratio 16:9

python -m video_agents.cli generate "cinematic drone over Basra" --agent fal --duration 5 --ratio 9:16 \
    --negative-prompt "blurry, low quality" --seed 42

# صورة → فيديو (image-to-video)
python -m video_agents.cli generate "the woman walks forward" --agent replicate \
    --image-url "https://example.com/photo.png"
```

### ج) من Python
```python
from video_agents import VideoClient

client = VideoClient()
result = client.generate(
    "لقطة سينمائية لمدينة البصرة ليلاً",
    agent="demo",          # أو fal / veo / kling / replicate / runway / pika / sora
    duration_seconds=5,
    aspect_ratio="16:9",
)
print(result.local_path)   # outputs/demo_1798238552.gif
print(result.video_url)
```

---

## 3) عبر OmniRouter Gateway

نفس نمط الصور (`/v1/images/generate`):

```bash
curl -X POST http://localhost:8000/v1/videos/generate \
  -H "Authorization: Bearer <YOUR_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{
        "prompt": "cinematic drone shot over Basra at sunset",
        "model": "demo",
        "duration_seconds": 5,
        "aspect_ratio": "16:9"
      }'
```

```bash
curl http://localhost:8000/v1/models/video -H "Authorization: Bearer <YOUR_API_KEY>"
```

الحقول: `prompt` (مطلوب)، `model` (وكيل: `demo`/`fal`/`veo`/...)، `duration_seconds` (1–30)،
`aspect_ratio` (`16:9`/`9:16`/`1:1`/`4:3`)، `negative_prompt`، `seed`، `image_url`، `output_dir`.

---

## 4) ربط مفتاح API

انسخ `.env.example` إلى `.env` وضع مفتاح وكيل واحد على الأقل:

```bash
cp .env.example .env
# مثال: FAL_KEY=xxxxxxxx
```

| الوكيل | وين تحصل المفتاح |
|---|---|
| `fal` | https://fal.ai/dashboard/keys |
| `veo` | https://aistudio.google.com/apikey |
| `kling` | من واجهة المطورين في https://app.klingai.com |
| `replicate` | https://replicate.com/account/api-tokens |
| `runway` | https://dev.runwayml.com |
| `pika` | https://pika.art |
| `sora` | https://platform.openai.com (وصول محدود) |
| `local` | شغّل ComfyUI على جهازك ثم `COMFYUI_URL=http://127.0.0.1:8188` |

> **ملاحظة:** `sora` يعتمد `OPENAI_API_KEY` الموجود أصلاً في المشروع. إذا لم يكن عندك وصول لـ Sora سيظهر خطأ واضح يقترح عليك وكلاء متاحة اليوم.

---

## 5) البنية | Architecture

```
video_agents/
├── models.py            # VideoGenerationRequest/Response, AgentInfo
├── client.py            # VideoClient — واجهة موحدة لكل الوكلاء
├── registry.py          # سجل الوكلاء (AGENTS, AGENT_INFO)
├── cli.py               # list / generate / batch / serve
├── server.py            # واجهة ويب + API
└── providers/
    ├── base.py          # BaseVideoProvider + أدوات مشتركة
    ├── demo.py          # وكيل تجريبي محلي (GIF/MP4)
    ├── fal.py           # Fal.ai
    ├── veo.py           # Google Veo (Gemini)
    ├── kling.py         # Kling AI (JWT بـ stdlib)
    ├── replicate.py     # Replicate
    ├── runway.py        # Runway Gen-4
    ├── pika.py          # Pika
    ├── sora.py          # OpenAI Sora
    └── local.py         # ComfyUI محلي

serverRouter/
├── core/datamodels.py   # + VideoGenerationRequest/Response
├── core/interfaces.py   # + VideoProvider ABC
├── core/models.py       # + VIDEO_MODELS
├── providers/videogen/  # محول يربط الوكلاء بالـ gateway
└── routes/video_routes.py  # POST /v1/videos/generate
```

**لإضافة وكيل جديد:** أنشئ `video_agents/providers/<name>.py` يرث `BaseVideoProvider` ونفّذ `generate()`،
ثم سجّله في `video_agents/registry.py` (AGENTS + AGENT_INFO). يظهر تلقائياً في الـ CLI والويب والـ gateway.

---

## 6) الاختبارات

```bash
python -m pytest tests/test_video_agents.py tests/test_video_gateway.py tests/test_video_batch.py tests/test_video_routes.py -q
```

---

## 7) دمج لاحق مع VoiceStudio

`VoiceStudio/` (مستودع منفصل داخل هذا المشروع) يوفر استنساخ صوت وتعليق صوتي وترجمة.
ممكن لاحقاً: توليد فيديو بـ `video_agents` ثم إضافة صوت/ترجمة بـ VoiceStudio.
حالياً VoiceStudio لا يولّد فيديو — هو لمعالجة الصوت فقط.

---

## أسئلة شائعة

**س: أريد فيديو حقيقي (ليس تجريبي) بأسرع وقت؟**
ج: `fal` أو `veo`. سجّل، خذ المفتاح، ضعه في `.env`، ثم `--agent fal`.

**س: الوكيل التجريبي يطلع GIF وليس MP4؟**
ج: لو `ffmpeg` موجود بجهازك يطلع MP4 تلقائياً مع الـ GIF. وإلا يطلع GIF يشتغل في كل المتصفحات.

**س: كيف أسوي فيديو عمودي لتيك توك؟**
ج: `--ratio 9:16` (أو في الويب اختر «9:16 عمودي»).

**س: الوكيل الحقيقي ياخذ وقت طويل؟**
ج: التوليد السحابي ياخذ من ٣٠ ثانية إلى دقائق. الوكلاء يرجعون برابط وفيديو يُحمَّل لمجلد `outputs/`.
