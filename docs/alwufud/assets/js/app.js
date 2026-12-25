/* =========================================================
   شركة الوفود للسفر والسياحة — site interactions
   Vanilla JS, no dependencies.
   ========================================================= */
(function () {
  "use strict";

  var WHATSAPP_NUMBER = "9647833293434";

  /* ---------- Header shadow on scroll ---------- */
  var header = document.getElementById("siteHeader");
  if (header) {
    var onScroll = function () {
      header.classList.toggle("is-stuck", window.scrollY > 8);
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  /* ---------- Mobile nav ---------- */
  var toggle = document.getElementById("navToggle");
  var nav = document.getElementById("siteNav");
  var closeNav = function () {
    document.body.classList.remove("nav-open");
    if (toggle) toggle.setAttribute("aria-expanded", "false");
  };

  if (toggle && nav) {
    toggle.addEventListener("click", function () {
      var open = document.body.classList.toggle("nav-open");
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
    });
    nav.addEventListener("click", function (e) {
      if (e.target.closest("a")) closeNav();
    });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape") closeNav();
    });
    window.addEventListener("resize", function () {
      if (window.innerWidth > 860) closeNav();
    });
  }

  /* ---------- Reveal on scroll ---------- */
  var revealItems = Array.prototype.slice.call(document.querySelectorAll(".reveal"));
  if ("IntersectionObserver" in window && revealItems.length) {
    var io = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-in");
            io.unobserve(entry.target);
          }
        });
      },
      { rootMargin: "0px 0px -8% 0px", threshold: 0.08 }
    );
    revealItems.forEach(function (el) { io.observe(el); });
  } else {
    revealItems.forEach(function (el) { el.classList.add("is-in"); });
  }

  /* ---------- Gallery lightbox ---------- */
  var lightbox = document.getElementById("lightbox");
  var lightboxImg = document.getElementById("lightboxImg");
  var lightboxClose = document.getElementById("lightboxClose");

  var closeLightbox = function () {
    if (!lightbox) return;
    lightbox.classList.remove("is-open");
    document.body.style.overflow = "";
  };

  if (lightbox && lightboxImg) {
    document.querySelectorAll(".gallery figure img").forEach(function (img) {
      img.addEventListener("click", function () {
        lightboxImg.src = img.currentSrc || img.src;
        lightboxImg.alt = img.alt || "";
        lightbox.classList.add("is-open");
        document.body.style.overflow = "hidden";
      });
    });
    if (lightboxClose) lightboxClose.addEventListener("click", closeLightbox);
    lightbox.addEventListener("click", function (e) {
      if (e.target === lightbox) closeLightbox();
    });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape") closeLightbox();
    });
  }

  /* ---------- FAQ: open one at a time ---------- */
  var faqItems = Array.prototype.slice.call(document.querySelectorAll(".faq details"));
  faqItems.forEach(function (item) {
    item.addEventListener("toggle", function () {
      if (!item.open) return;
      faqItems.forEach(function (other) {
        if (other !== item) other.open = false;
      });
    });
  });

  /* ---------- Booking form -> WhatsApp ---------- */
  var form = document.getElementById("bookingForm");
  var status = document.getElementById("formStatus");

  if (form) {
    form.addEventListener("submit", function (e) {
      e.preventDefault();

      var get = function (id) {
        var el = document.getElementById(id);
        return el ? String(el.value || "").trim() : "";
      };

      var name = get("fName");
      var phone = get("fPhone");

      if (name.length < 3) {
        showStatus("اكتب اسمك الكامل من فضلك.", true);
        document.getElementById("fName").focus();
        return;
      }
      var digits = phone.replace(/\D/g, "");
      if (digits.length < 10) {
        showStatus("رقم الهاتف غير صحيح — اكتب مثل 07701234567.", true);
        document.getElementById("fPhone").focus();
        return;
      }

      var lines = [
        "طلب حجز / استفسار — موقع شركة الوفود للسفر والسياحة",
        "",
        "الاسم: " + name,
        "الهاتف: " + phone,
        "الوجهة / البرنامج: " + get("fDest"),
        "عدد المسافرين: " + (get("fPeople") || "غير محدد"),
        "التاريخ التقريبي: " + (get("fDate") || "غير محدد"),
        "محافظة السكن: " + (get("fCity") || "غير محدد")
      ];

      var notes = get("fNotes");
      if (notes) lines.push("ملاحظات: " + notes);

      var url = "https://wa.me/" + WHATSAPP_NUMBER + "?text=" + encodeURIComponent(lines.join("\n"));

      var win = window.open(url, "_blank");
      if (!win) window.location.href = url;

      showStatus("تم تجهيز رسالتك ✅ — أكمل الإرسال في واتساب وراح نرد عليك بأسرع وقت.", false);
      form.reset();
    });
  }

  function showStatus(message, isError) {
    if (!status) return;
    status.textContent = message;
    status.style.color = isError ? "#c0392b" : "#0e8f86";
    status.classList.add("is-visible");
  }

  /* ---------- Footer year ---------- */
  var yearEl = document.getElementById("year");
  if (yearEl) yearEl.textContent = String(new Date().getFullYear());

  /* ---------- Smooth scroll offset for sticky header ---------- */
  document.querySelectorAll('a[href^="#"]').forEach(function (link) {
    link.addEventListener("click", function (e) {
      var id = link.getAttribute("href");
      if (!id || id === "#") return;
      var target = document.querySelector(id);
      if (!target) return;
      e.preventDefault();
      var offset = (header ? header.offsetHeight : 0) + 12;
      var top = target.getBoundingClientRect().top + window.scrollY - offset;
      window.scrollTo({ top: top < 0 ? 0 : top, behavior: "smooth" });
      history.replaceState(null, "", id);
    });
  });
})();
