# 🚀 Publishing Video Studio — نشر الموقع للناس مجاناً

هذا الموقع **Video Studio** هو تطبيق ويب صغير (FastAPI + واجهة HTML عربية/إنجليزية) يوفر وكلاء AI
لتوليد الفيديو — ٩ وكلاء، اثنين منهم يعملان بدون أي مفتاح (`demo`, `local`) و٨ سحابية تحتاج مفتاحاً عند التسجيل.
هذا الدليل يشرح كل طريقة لمشاركته مع الناس.

الموقع صفر الاعتمادات الخطرة: لا يطلبك أي كلمة مرور للتخزين، ويستخدم فقط مفتاح الوكيل الذي تختاره.

---

## الطريقة ١) إرسال الملف للناس مباشرة (الأسرع)

أبسط شيء — نسخة واحدة جاهزة للتشغيل على جهاز المستلم:

```bash
# من جذر المشروع: أنشئ ملف ZIP يحتوي على التطبيق كاملاً (بدون outputs/ ومفاتيح .env)
mkdir -p outputs/publish
zip -r outputs/publish/video-studio-standalone.zip \
  video_agents requirements-video.txt start-video-studio.sh Dockerfile .dockerignore \
  README.md docs/VIDEO_AGENTS.md \
  -x "video_agents/__pycache__/*" "*.pyc"
```

ثم أرسل الملف بالتليغرام/الإيميل/Drive. عند المستلم:

```bash
unzip video-studio-standalone.zip -d video-studio
cd video-studio
./start-video-studio.sh
# افتح المتصفح: http://localhost:8000
```

ما يفعله الملف: يفحص Python، يسوي نسخة افتراضية (venv)، يثبّت الاعتمادات، ويشغّل الخادم على `:8000`.
**لا يحتاج أي مفتاح** للمستخدمين المجانيين (`demo`) — الوكلاء السحابيون يولدون خطأ واضحاً بدون مفتاح.

---

## الطريقة ٢) Docker (لمن يملك Docker)

```bash
docker build -t video-studio .
docker run -p 8000:8000 video-studio
# افتح: http://localhost:8000
```

---

## الطريقة ٣) نشر سحابي مجاني على الإنترنت (أي ملف، أي جهاز، أي شخص)

الموقع تطبيق ويب واحداً يعمل على أي host يدعم Python — كل ما تحتاجه كتابة المتغيرات/المفاتيح في لوحة إعدادات الموقع. هنا أشهر ٣ خيارات مجانية:

### أ) Hugging Face Spaces (سهل جداً)
1. سجّل في https://huggingface.co وافتح `Spaces` ← `Create new Space`.
2. اختر **Docker SDK** وافعل السيرفر.
3. اختر GitHub repo / upload مباشرة — ارفع نسخة `Dockerfile` + `video_agents/` + `requirements-video.txt`.
4. في إعدادات الـ Space اضبط `port` = **8000** (الـ Dockerfile يقرأ `PORT` تلقائياً).
5. الأداة/المفاتيح: ضع أي `FAL_KEY`/`GEMINI_API_KEY` إلخ. في `Environment variables` بالـ Space — **لا تسحب مفتاحاً داخل الملفات**.
6. النتيجة: رابط عام `https://<username>-video-studio.hf.space` مجاناً و HTTPS.

### ب) Render (مجاني، خدمة Web Service)
1. سجّل في https://render.com ثم `New → Web Service`.
2. اختر هذا GitHub repo (أو ارفع ملفك compression zip-extract).
3. الإعدادات:
   - Build Command: `pip install -r requirements-video.txt`
   - Start Command: `python -m video_agents.cli serve` (أو `python -m video_agents.cli serve --port $PORT`)
   - Environment: `PORT=8000`
4. اضغط **Deploy** — الـ Render سيعطيك رابطاً مجانياً (`https://<app>.onrender.com`).

### ج) Fly.io (مجاني لحركة متواضعة)
```bash
fly launch        # اختر Dockerfile
fly secrets set FAL_KEY=xxxx
fly deploy
```

---

## الطريقة ٤) مشاركة مؤقتة بـ ngrok (للتجربة السريعة بدون نشر)

```bash
# بدون نشر — ngrok أو cloudflared من داخل كلفة:
ngrok http 8000
```

يعطي رابطاً `https://<something>.ngrok.io` لآخر ١٢ ساعة كل مرة. مناسب للعرض وليس للإنتاج.

---

## قبل النشر — قائمة تحقق

- [ ] **لا تُدرج أي مفاتيح داخل الملفات** — المفاتيح فقط عبر متغيرات البيئة أو إعدادات الـ hosting.
- [ ] لا تضف ملف `.env` إلى أي Git push أو ZIP.
- [ ] `outputs/` (الفيديوهات المُولّدة) لا تُرفع أبداً.
- [ ] **الوكيل demo** يعمل بدون أي مفتاح — قدّم فقط demo لتجربة الـ UI قبل أي محاولة سحابية.
- [ ] أي وكيل سحابي (fal/veo/...) يتطلب مفتاح حين التشغيل — أضف env var في Host.
- [ ] خادم الويب يعمل على `0.0.0.0` (افتراضي في هذا المشروع) — لا تتركه على `127.0.0.1` قبل النشر.

---

## الملاحظات

- هذا المشروع **video_agents** هو حزمة مستقلة — لا يحتاج v2 (`src/omni`) ولا الـ gateway (`serverRouter`) — لذلك النشر بسيط ولا يتطلب `firebase-admin`.
- الموقع في حالته الافتراضية (demo + local) يعمل بشكل صحيح بدون أي مفتاح — ليمنع الملل عند فتح الموقع.
- **للنشر الفعلي** أنت (User) من يقوم بإنشاء حسابات الـ hosting وتسجيل مفتاح المفاتيح — لا يمكنني إنشاء تلك الحسابات نيابة عنك لأنها تحتاج هوية شخصية. هذا الدليل يعطي المسار لما طلبت: "انسخه وارسله للناس وانشره".
