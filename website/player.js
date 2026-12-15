/* Run player for the ConstructionBench page: a clip of one run that can be dragged through and resumed, with the
   run's transcript beside it, kept in step with the clip. Clips and transcripts come from build_media.py:
   media/runs/<id>.mp4, data/runs/<id>.js (loaded as a script, so the page also works from disk), data/runs.js. */
(function () {
  "use strict";
  var M = window.CB_RUNS;
  if (!M) return;
  var CLIP = M.clipSeconds, RUNS = M.runs, BY = {};
  RUNS.forEach(function (r) { BY[r.id] = r; });
  var NS = "http://www.w3.org/2000/svg";
  var MODEL = { gpt: "GPT 6.1 Sol", claude: "Claude Opus 5.5", argon: "Gemini 4 Argon", kimi: "Kimi K3" };
  var PIC = { landscape: "Landscape", abstract: "Abstract", tokyo: "City photo", camo: "Camouflage", splats: "Splats", village: "Village", castle: "Castle", pyramid: "Pyramid", tower: "Tower" };
  var TASK = { jigsaw: "Jigsaw puzzle", plain: "3D structure", weighted: "3D with heavy bricks" };
  var ORDER = { model: ["gpt", "claude", "argon", "kimi"], pic: ["landscape", "abstract", "tokyo", "camo", "splats", "village", "castle", "pyramid", "tower"], task: ["jigsaw", "plain", "weighted"] };
  var calm = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function h(tag, text, cls) { var e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; }
  function clear(e) { while (e.firstChild) e.removeChild(e.firstChild); }
  function clock(sec) { sec = Math.max(0, Math.round(sec)); return Math.floor(sec / 60) + ":" + ("0" + sec % 60).slice(-2); }
  function icon(d) {
    var svg = document.createElementNS(NS, "svg"); svg.setAttribute("viewBox", "0 0 16 16"); svg.setAttribute("width", "14"); svg.setAttribute("height", "14"); svg.setAttribute("aria-hidden", "true");
    var p = document.createElementNS(NS, "path"); p.setAttribute("d", d); p.setAttribute("fill", "currentColor"); svg.appendChild(p); return svg;
  }
  var PLAY = "M4 2l10 6-10 6z", PAUSE = "M3 2h4v12H3zM9 2h4v12H9z";

  /* transcripts arrive as scripts that call CBRun({...}) */
  var waiting = {}, logs = {};
  window.CBRun = function (d) { logs[d.id] = d; (waiting[d.id] || []).forEach(function (cb) { cb(d); }); delete waiting[d.id]; };
  function loadLog(id, cb) {
    if (logs[id]) return cb(logs[id]);
    if (waiting[id]) return void waiting[id].push(cb);
    waiting[id] = [cb];
    var sc = document.createElement("script"); sc.src = "data/runs/" + id + ".js";
    sc.onerror = function () { (waiting[id] || []).forEach(function (f) { f(null); }); delete waiting[id]; };
    document.head.appendChild(sc);
  }

  function outcome(r) {
    var what = r.task === "jigsaw" ? r.size + "-piece " + PIC[r.pic].toLowerCase() + " jigsaw" : r.size + "-brick " + PIC[r.pic].toLowerCase() + (r.level ? ", " + r.level + "% heavy bricks" : "");
    var how = r.solved ? "Solved in " + r.minutes + " min." : "Ended " + r.final + "% correct after " + r.minutes + " min.";
    return [MODEL[r.model] + ", " + r.team + (r.team === 1 ? " agent" : " agents") + ", " + what + ".", how];
  }

  /* A player keeps its own clock in run time (seconds at the table) and shows the clip frame for that moment, so
     speed is measured against real time: at 1x a run plays as long as it really took. The clip is only a store of
     frames (CLIP seconds at FPS frames a second, then a short hold on the last frame); the video itself never plays. */
  var FPS = 12, HOLD_MS = 1500, MIN_SPEED = 1, MAX_SPEED = 200, PRESETS = [1, 5, 10, 25, 50, 100];
  function niceSpeed(s) { return s < 10 ? Math.round(s * 2) / 2 : s < 100 ? Math.round(s) : Math.round(s / 5) * 5; }
  function speedFor(tEnd) {  // the preset that brings the whole run closest to about 20 seconds
    var want = tEnd / 20, best = PRESETS[0];
    PRESETS.forEach(function (p) { if (Math.abs(Math.log(p / want)) < Math.abs(Math.log(best / want))) best = p; });
    return best;
  }

  function Player(root) {
    var cap = root.querySelector("figcaption");
    var screen = h("div", null, "screen"), video = document.createElement("video");
    video.muted = true; video.playsInline = true; video.setAttribute("playsinline", ""); video.preload = "auto";
    screen.appendChild(video);
    var bar = h("div", null, "transport"), pp = h("button", null, "pp"), scrub = document.createElement("input"), time = h("span", "0:00", "clock");
    pp.type = "button";
    scrub.type = "range"; scrub.min = 0; scrub.max = 1000; scrub.value = 0; scrub.className = "scrub"; scrub.setAttribute("aria-label", "Position in the run");
    var rateSlider = document.createElement("input"), rateBtn = h("button", null, "rate");
    rateSlider.type = "range"; rateSlider.min = "0"; rateSlider.max = "1000"; rateSlider.step = "1"; rateSlider.className = "rate-slider";
    rateSlider.setAttribute("aria-label", "Playback speed, against real time"); rateBtn.type = "button"; rateBtn.setAttribute("aria-label", "Change playback speed");
    bar.appendChild(pp); bar.appendChild(scrub); bar.appendChild(time); bar.appendChild(rateSlider); bar.appendChild(rateBtn);
    var tr = h("div", null, "transcript"), head = h("div", null, "tr-head"), who = document.createElement("select"), actsLabel = h("label"), acts = document.createElement("input");
    var list = h("ol", null, "tr-lines");
    who.setAttribute("aria-label", "Show one agent"); acts.type = "checkbox"; list.tabIndex = 0; list.setAttribute("aria-label", "Transcript");
    actsLabel.appendChild(acts); actsLabel.appendChild(document.createTextNode(" Actions"));
    head.appendChild(h("span", "Transcript", "label")); head.appendChild(who); head.appendChild(actsLabel);
    tr.appendChild(head); tr.appendChild(list);
    root.insertBefore(screen, cap); root.insertBefore(bar, cap); root.appendChild(tr);

    var meta = null, log = null, tEnd = 1, runT = 0, speed = 10, userSpeed = null, playing = false, dragging = false, wasPlaying = false;
    var holdUntil = 0, last = 0, raf = 0, shownFrame = -1, items = [], cur = -1, reading = false;

    function frac() { return tEnd > 0 ? Math.min(1, runT / tEnd) : 0; }
    function setButton() { clear(pp); pp.appendChild(icon(playing ? PAUSE : PLAY)); pp.setAttribute("aria-label", playing ? "Pause" : "Play"); }
    function setSpeed(s, byUser) {
      speed = niceSpeed(Math.max(MIN_SPEED, Math.min(MAX_SPEED, s)));
      if (byUser) userSpeed = speed;
      rateSlider.value = String(Math.round(1000 * Math.log(speed / MIN_SPEED) / Math.log(MAX_SPEED / MIN_SPEED)));
      rateBtn.textContent = speed + "×";
    }
    function showFrame() {  // move the paused video to the frame for runT, only when that frame changes
      var last = Math.round(CLIP * FPS), f = Math.min(last, Math.floor(frac() * CLIP * FPS));
      if (f === shownFrame || video.readyState < 1) return;
      shownFrame = f;
      try { video.currentTime = Math.min((f + 0.5) / FPS, (video.duration || CLIP) - 0.01); } catch (e) {}
    }
    function mark(now) {
      var lo = 0, hi = items.length;                       // last line at or before now
      while (lo < hi) { var mid = (lo + hi) >> 1; if (items[mid].t <= now) lo = mid + 1; else hi = mid; }
      var idx = lo - 1;
      if (idx === cur) return;
      for (var i = Math.min(idx, cur) + 1; i <= Math.max(idx, cur); i++) if (items[i]) items[i].el.classList.toggle("future", i > idx);
      cur = idx;
      if (!reading && idx >= 0) { var el = items[idx].el; list.scrollTop = el.offsetTop + el.offsetHeight - list.clientHeight + 10; }
      if (!reading && idx < 0) list.scrollTop = 0;
    }
    function sync() {
      if (!dragging) scrub.value = Math.round(frac() * 1000);
      time.textContent = clock(runT) + " / " + clock(tEnd);
      mark(runT);
      showFrame();
    }
    function tick(now) {
      var dt = Math.min(0.25, (now - last) / 1000); last = now;
      if (holdUntil) { if (now >= holdUntil) { holdUntil = 0; runT = 0; } }
      else { runT += dt * speed; if (runT >= tEnd) { runT = tEnd; holdUntil = now + HOLD_MS; } }
      sync();
      raf = playing ? requestAnimationFrame(tick) : 0;
    }
    function play() {
      if (playing) return;
      playing = true; holdUntil = 0; if (runT >= tEnd) runT = 0;
      last = performance.now(); raf = requestAnimationFrame(tick); setButton();
    }
    function pause() { playing = false; if (raf) cancelAnimationFrame(raf); raf = 0; setButton(); }
    function seekTo(t) { runT = Math.max(0, Math.min(tEnd, t)); holdUntil = 0; sync(); }

    function rebuild() {
      clear(list); items = []; cur = -1;
      if (!log) { list.appendChild(h("li", "The transcript for this run could not be loaded.", "empty")); return; }
      var only = who.value === "" ? -1 : +who.value, all = acts.checked, frag = document.createDocumentFragment();
      log.lines.forEach(function (ln) {
        if (only >= 0 && ln[1] !== only) return;
        if (!all && (ln[2] === "a" || ln[2] === "f")) return;
        var li = h("li", null, "future k-" + ln[2]), p = h("p");
        li.appendChild(h("time", clock(ln[0]))); li.appendChild(h("b", log.agents[ln[1]]));
        if (ln[4]) p.appendChild(h("span", "to " + ln[4] + ": ", "to"));
        p.appendChild(document.createTextNode(ln[3])); li.appendChild(p);
        li.addEventListener("click", function () { seekTo(ln[0] + 0.05); });
        frag.appendChild(li); items.push({ t: ln[0], el: li });
      });
      if (!items.length) frag.appendChild(h("li", all ? "Nothing here for this agent." : "Nothing said. Tick Actions to see what was done.", "empty"));
      list.appendChild(frag);
      sync();
    }

    pp.addEventListener("click", function () { if (playing) pause(); else play(); });
    video.addEventListener("click", function () { if (playing) pause(); else play(); });
    video.addEventListener("loadedmetadata", function () { shownFrame = -1; sync(); });
    /* dragging the bar pauses, follows the pointer, and resumes on release if it was playing */
    scrub.addEventListener("input", function () {
      if (!dragging) { dragging = true; wasPlaying = playing; pause(); }
      seekTo(scrub.value / 1000 * tEnd);
    });
    function release() { if (!dragging) return; dragging = false; sync(); if (wasPlaying) play(); }
    scrub.addEventListener("change", release);
    scrub.addEventListener("pointerup", release);
    scrub.addEventListener("keyup", release);
    rateSlider.addEventListener("input", function () {
      setSpeed(MIN_SPEED * Math.pow(MAX_SPEED / MIN_SPEED, rateSlider.value / 1000), true);
    });
    rateBtn.addEventListener("click", function () {
      var next = PRESETS.filter(function (p) { return p > speed + 1e-6; })[0];
      setSpeed(next == null ? PRESETS[0] : next, true);
    });
    list.addEventListener("pointerenter", function () { reading = true; });
    list.addEventListener("pointerleave", function () { reading = false; });
    who.addEventListener("change", rebuild);
    acts.addEventListener("change", rebuild);

    this.load = function (id, autoplay) {
      pause();
      meta = BY[id]; log = null; items = []; cur = -1; runT = 0; holdUntil = 0; shownFrame = -1;
      clear(list); clear(who);
      if (!meta) { list.appendChild(h("li", "This run is not available.", "empty")); return; }
      tEnd = meta.minutes * 60;
      setSpeed(userSpeed != null ? userSpeed : speedFor(tEnd));
      if (root.hasAttribute("data-poster")) video.poster = "media/runs/" + id + ".jpg";
      video.src = "media/runs/" + id + ".mp4"; video.load(); setButton(); sync();
      list.appendChild(h("li", "Loading the transcript…", "empty"));
      loadLog(id, function (d) {
        if (!meta || meta.id !== id) return;
        log = d;
        if (d) { tEnd = d.tEnd; if (userSpeed == null) setSpeed(speedFor(tEnd)); }
        clear(who);
        var all = h("option", "All " + (d ? d.agents.length : "") + " agents"); all.value = ""; who.appendChild(all);
        if (d) d.agents.forEach(function (a, i) { var o = h("option", a); o.value = String(i); who.appendChild(o); });
        rebuild();
      });
      if (autoplay && !calm) play();
    };
  }

  /* the players on the front page */
  document.querySelectorAll(".player[data-run]").forEach(function (el) { new Player(el).load(el.getAttribute("data-run"), true); });

  /* the run picker: any run in the paper */
  var browser = document.getElementById("run-browser");
  if (browser) {
    var pick = browser.querySelector(".pick"), figure = browser.querySelector(".player"), caption = figure.querySelector("figcaption"), player = new Player(figure);
    var DIMS = [["task", "Task"], ["model", "Model"], ["pic", "Picture"], ["size", "Size"], ["team", "Agents"], ["level", "Heavy bricks"]];
    var sel = BY["jigsaw-gpt-landscape-144-8"] || RUNS[0], started = false;
    sel = { task: sel.task, model: sel.model, pic: sel.pic, size: sel.size, team: sel.team, level: sel.level };
    function match(r, s, skip) { return DIMS.every(function (d) { return d[0] === skip || r[d[0]] === s[d[0]]; }); }
    function values(dim) {
      var seen = [];
      RUNS.forEach(function (r) { if ((dim === "task" || r.task === sel.task) && seen.indexOf(r[dim]) < 0) seen.push(r[dim]); });
      return ORDER[dim] ? ORDER[dim].filter(function (v) { return seen.indexOf(v) >= 0; }) : seen.sort(function (a, b) { return a - b; });
    }
    function label(dim, v) {
      if (dim === "task") return TASK[v];
      if (dim === "model") return MODEL[v];
      if (dim === "pic") return PIC[v];
      if (dim === "level") return v + "%";
      return String(v);
    }
    function choose(dim, v) {
      var next = {}; DIMS.forEach(function (d) { next[d[0]] = sel[d[0]]; }); next[dim] = v;
      var best = null, score = -1;                         // the run with this value that keeps the most of the other choices
      RUNS.forEach(function (r) {
        if (r[dim] !== v || (dim !== "task" && r.task !== sel.task)) return;
        var sc = 0; DIMS.forEach(function (d) { if (r[d[0]] === next[d[0]]) sc += d[0] === "model" ? 3 : d[0] === "size" || d[0] === "team" ? 2 : 1; });
        if (sc > score) { score = sc; best = r; }
      });
      if (!best) return;
      DIMS.forEach(function (d) { sel[d[0]] = best[d[0]]; });
      draw(true);
    }
    function draw(play) {
      clear(pick);
      DIMS.forEach(function (d) {
        var dim = d[0], vals = values(dim);
        if (dim === "level" && sel.task !== "weighted") return;
        var row = h("div", null, "seg"); row.setAttribute("role", "group");
        var name = dim === "pic" && sel.task !== "jigsaw" ? "Design" : dim === "size" ? (sel.task === "jigsaw" ? "Pieces" : "Bricks") : d[1];
        row.setAttribute("aria-label", name); row.appendChild(h("span", name, "label"));
        vals.forEach(function (v) {
          var b = h("button", label(dim, v)); b.type = "button"; b.setAttribute("aria-pressed", String(sel[dim] === v));
          if (!RUNS.some(function (r) { var s2 = {}; DIMS.forEach(function (q) { s2[q[0]] = sel[q[0]]; }); s2[dim] = v; return match(r, s2); })) b.className = "other";
          b.addEventListener("click", function () { choose(dim, v); });
          row.appendChild(b);
        });
        pick.appendChild(row);
      });
      var run = RUNS.filter(function (r) { return match(r, sel); })[0];
      clear(caption);
      if (!run) { caption.textContent = "No run with this setting."; return; }
      var text = outcome(run); caption.appendChild(h("b", text[0])); caption.appendChild(document.createTextNode(" " + text[1]));
      player.load(run.id, play);
    }
    /* the picker's clip is only fetched once the section is near the screen */
    function start() { if (started) return; started = true; draw(false); }
    if (window.IntersectionObserver) new IntersectionObserver(function (es, ob) { if (es.some(function (e) { return e.isIntersecting; })) { ob.disconnect(); start(); } }, { rootMargin: "600px" }).observe(browser);
    setTimeout(start, 4000);  // in case the observer never reports (some embedded or headless views)
  }
})();
