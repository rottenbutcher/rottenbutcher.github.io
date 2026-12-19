(function () {
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---------- Background video ---------- */
  const video = document.querySelector(".bg-video");
  if (video) {
    if (reduceMotion) {
      video.removeAttribute("autoplay");
      video.pause();
    } else {
      // Mobile gets the lighter file
      const small = window.matchMedia("(max-width: 760px)").matches;
      const mp4 = video.canPlayType('video/mp4; codecs="avc1.640028"');
      const ext = mp4 ? "mp4" : "webm";
      const base = small ? "assets/bg-mobile." : "assets/bg.";
      video.src = base + ext;
      video.play().catch(() => {});
    }
  }

  /* ---------- Header + background dim on scroll ---------- */
  const header = document.querySelector(".site-header");
  const root = document.documentElement;
  const onScroll = () => {
    const y = window.scrollY;
    const vh = window.innerHeight;
    header.classList.toggle("scrolled", y > 40);
    // 0.15 at the top → 0.75 after one screen of scrolling
    const dim = 0.15 + Math.min(y / vh, 1) * 0.6;
    root.style.setProperty("--dim", dim.toFixed(3));
  };
  onScroll();
  window.addEventListener("scroll", onScroll, { passive: true });

  /* ---------- Mobile menu ---------- */
  const btn = document.querySelector(".menu-btn");
  const nav = document.querySelector(".nav");
  const closeMenu = () => {
    nav.classList.remove("open");
    header.classList.remove("menu-open");
    btn.setAttribute("aria-expanded", "false");
  };
  btn.addEventListener("click", () => {
    const open = nav.classList.toggle("open");
    header.classList.toggle("menu-open", open);
    btn.setAttribute("aria-expanded", String(open));
  });
  nav.querySelectorAll("a").forEach((a) => a.addEventListener("click", closeMenu));

  /* ---------- Active nav link ---------- */
  const links = [...nav.querySelectorAll('a[href^="#"]')];
  const sections = links.map((a) => document.querySelector(a.getAttribute("href"))).filter(Boolean);
  if ("IntersectionObserver" in window) {
    const spy = new IntersectionObserver(
      (entries) => {
        entries.forEach((e) => {
          links.forEach((a) => {
            if (a.getAttribute("href") === "#" + e.target.id) a.classList.toggle("active", e.isIntersecting);
          });
        });
      },
      { rootMargin: "-45% 0px -50% 0px" }
    );
    sections.forEach((s) => spy.observe(s));

    /* ---------- Reveal on scroll ---------- */
    if (!reduceMotion) {
      const io = new IntersectionObserver(
        (entries) => {
          entries.forEach((e) => {
            if (e.isIntersecting) {
              e.target.classList.add("in");
              io.unobserve(e.target);
            }
          });
        },
        { rootMargin: "0px 0px -10% 0px" }
      );
      document.querySelectorAll(".reveal").forEach((el) => io.observe(el));
    } else {
      document.querySelectorAll(".reveal").forEach((el) => el.classList.add("in"));
    }
  } else {
    document.querySelectorAll(".reveal").forEach((el) => el.classList.add("in"));
  }


  /* ---------- Lightbox for photos ---------- */
  const photos = document.querySelectorAll("a.photo");
  if (photos.length) {
    const box = document.createElement("figure");
    box.className = "lightbox";
    box.setAttribute("role", "dialog");
    box.setAttribute("aria-modal", "true");
    box.innerHTML = '<button class="close" aria-label="Close">×</button><img alt=""><figcaption></figcaption>';
    document.body.appendChild(box);
    const img = box.querySelector("img");
    const cap = box.querySelector("figcaption");
    let last = null;
    const close = () => { box.classList.remove("open"); document.body.style.overflow = ""; if (last) last.focus(); };
    photos.forEach((a) => a.addEventListener("click", (e) => {
      e.preventDefault();
      last = a;
      img.src = a.getAttribute("href");
      img.alt = a.dataset.caption || "";
      cap.textContent = a.dataset.caption || "";
      box.classList.add("open");
      document.body.style.overflow = "hidden";
      box.querySelector(".close").focus();
    }));
    box.addEventListener("click", close);
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && box.classList.contains("open")) close(); });
  }
})();

/* ---------- itch.io games & stats (Hobby page) ----------
   Data: assets/data/itch-stats.json, refreshed hourly by .github/workflows/itch-stats.yml.
   - Games already written in hobby.html get their count filled in.
   - Any other published game on itch.io gets a tile added automatically.
   Each game shows views and downloads; the total line sums all published games. */
(function () {
  const grid = document.querySelector(".games");
  if (!grid) return;
  const esc = (t) => String(t == null ? "" : t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (n) => (typeof n === "number" ? n : 0).toLocaleString("en-US");
  const statText = (g) => `${fmt(g.views)} views · ${fmt(g.downloads)} downloads`;
  fetch("assets/data/itch-stats.json?t=" + Date.now(), { cache: "no-store" })
    .then((r) => (r.ok ? r.json() : null))
    .then((data) => {
      if (!data || !data.games) return;
      const known = new Set();
      document.querySelectorAll("[data-itch-url]").forEach((el) => {
        const url = el.dataset.itchUrl.replace(/\/$/, "");
        known.add(url);
        const g = data.games[url];
        if (!g) return;
        const t = statText(g);
        if (t) { el.textContent = t; el.hidden = false; }
      });
      const total = document.querySelector(".games-total");
      if (total) {
        const list = Object.values(data.games).filter((g) => g.published !== false);
        const v = list.reduce((n, g) => n + (g.views || 0), 0);
        const d = list.reduce((n, g) => n + (g.downloads || 0), 0);
        total.innerHTML = `<span class="nw">Total across ${list.length} games</span> <span class="nw"><strong>${fmt(v)}</strong> views</span> · <span class="nw"><strong>${fmt(d)}</strong> downloads</span>${typeof data.followers === "number" && data.followers > 0 ? ` · <span class="nw"><strong>${fmt(data.followers)}</strong> ${data.followers === 1 ? "follower" : "followers"}</span>` : ""}`;
        total.hidden = false;
      }
      Object.entries(data.games).forEach(([url, g]) => {
        if (known.has(url) || g.published === false || !/^https:\/\//.test(url)) return;
        const a = document.createElement("a");
        a.className = "game";
        a.href = url;
        a.target = "_blank";
        a.rel = "noopener";
        const coverSrc = g.cover_local || (g.cover && /^https:\/\//.test(g.cover) ? g.cover : "");
        const cover = coverSrc
          ? `<img src="${esc(coverSrc)}" alt="${esc(g.title)} cover" width="315" height="250" loading="lazy" onerror="this.replaceWith(Object.assign(document.createElement('span'),{className:'game-nocover',textContent:this.alt.replace(/ cover$/,'')}))">`
          : `<span class="game-nocover">${esc(g.title)}</span>`;
        const t = statText(g);
        a.innerHTML = `${cover}
          <span class="game-body">
            <strong>${esc(g.title)}</strong>
            <span class="game-meta">${g.genre ? esc(g.genre.replace(/, /g, " · ")) + " · " : ""}${g.type === "html" ? "Play in browser" : "Download"}</span>
            ${t ? `<span class="game-stats">${esc(t)}</span>` : ""}
            ${(g.short_text || g.description) ? `<span class="game-desc">${esc(g.short_text || g.description)}</span>` : ""}
          </span>`;
        grid.appendChild(a);
      });
    })
    .catch(() => {});
})();

/* ---------- Today's visitors (top right) ----------
   Counter: Abacus (https://abacus.jasoncameron.dev), free, no account.
   One counter per day in Korean time; each browser is counted once a day.
   Local previews only read the number, so they never add to it. */
(function () {
  const box = document.querySelector(".visits");
  if (!box) return;
  const API = "https://abacus.jasoncameron.dev";
  const NS = "rottenbutcher.github.io";
  const day = new Intl.DateTimeFormat("en-CA", { timeZone: "Asia/Seoul" }).format(new Date()); // 2026-12-13
  const key = "today-" + day.replace(/-/g, "");
  const live = location.hostname === "rottenbutcher.github.io";

  let counted = false;
  try { counted = localStorage.getItem("visit-day") === day; } catch (e) {}
  const action = live && !counted ? "hit" : "get";

  fetch(`${API}/${action}/${NS}/${key}`, { cache: "no-store" })
    .then((r) => (r.ok ? r.json() : r.status === 404 ? { value: 0 } : null))
    .then((data) => {
      if (!data || typeof data.value !== "number") return;
      if (action === "hit") { try { localStorage.setItem("visit-day", day); } catch (e) {} }
      box.querySelector(".visits-num").textContent = data.value.toLocaleString("en-US");
      box.hidden = false;
    })
    .catch(() => {});
})();

/* ---------- Latest release version next to installer buttons ----------
   Reads the GitHub releases API (no key) and shows e.g. "v2.3.0 · 69 MB".
   Cached for an hour per browser; stays hidden if the request fails. */
(function () {
  const els = document.querySelectorAll(".dl-ver[data-release]");
  if (!els.length) return;
  const show = (el, rel) => {
    if (!rel || !rel.tag) return;
    const a = (rel.assets || []).find((x) => x.name === el.dataset.asset);
    el.textContent = rel.tag + (a ? ` · ${Math.max(1, Math.round(a.size / 1048576))} MB` : "");
    el.hidden = false;
  };
  els.forEach((el) => {
    const repo = el.dataset.release;
    const key = "rel:" + repo;
    try {
      const c = JSON.parse(sessionStorage.getItem(key) || "null");
      if (c && Date.now() - c.t < 3600e3) { show(el, c.rel); return; }
    } catch (e) {}
    fetch(`https://api.github.com/repos/${repo}/releases/latest`, { headers: { Accept: "application/vnd.github+json" } })
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (!d || !d.tag_name) return;
        const rel = { tag: d.tag_name, assets: (d.assets || []).map((x) => ({ name: x.name, size: x.size })) };
        try { sessionStorage.setItem(key, JSON.stringify({ t: Date.now(), rel })); } catch (e) {}
        show(el, rel);
      })
      .catch(() => {});
  });
})();
