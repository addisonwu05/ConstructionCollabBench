/* Charts for the ConstructionBench page, drawn as SVG from window.CB (data/site_data.js, written by build_data.py).
   Three forms: line panels that share one crosshair, x/y line charts, bar charts, and labelled scatter plots.
   Colours are the paper's: one colour per model, a light-to-dark blue ramp for team size. No grid lines. */
(function () {
  "use strict";
  var CB = window.CB;
  if (!CB) return;
  var NS = "http://www.w3.org/2000/svg";
  var MODELS = Object.keys(CB.models), MAIN = ["gpt", "claude", "argon"];
  var SHORT = { gpt: "GPT", claude: "Claude", argon: "Argon", kimi: "Kimi" };
  var PLAIN = "#1b76d2", WEIGHTED = "#dc8969", LIGHT = "#e8a080", HEAVY = "#b5482a", BAR = "#3182bd";

  function s(tag, attrs, parent) { var e = document.createElementNS(NS, tag); for (var k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
  function h(tag, text, cls) { var e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; }
  function clear(e) { while (e.firstChild) e.removeChild(e.firstChild); }
  function times(v, d) { return v.toFixed(d == null ? 1 : d) + "×"; }
  function agents(n) { return n + (n === 1 ? " agent" : " agents"); }
  function onResize(el, fn) { if (window.ResizeObserver) new ResizeObserver(fn).observe(el); else window.addEventListener("resize", fn); }

  function makeTip(chartEl) {
    var tip = h("div", null, "tip"); tip.hidden = true; chartEl.appendChild(tip);
    return {
      show: function (head, rows, x, y) {
        clear(tip);
        tip.appendChild(h("div", head, "tip-head"));
        rows.forEach(function (r) {
          var row = h("div", null, "row"), key = h("i"); key.style.borderTopColor = r.color || "transparent";
          row.appendChild(key); row.appendChild(h("span", r.label)); row.appendChild(h("b", r.value)); tip.appendChild(row);
        });
        tip.hidden = false;
        var cw = chartEl.clientWidth, tw = tip.offsetWidth, th = tip.offsetHeight, left = x + 14;
        if (left + tw > cw) left = x - 14 - tw;
        if (left < 0) left = Math.max(0, Math.min(cw - tw, x + 14));
        tip.style.left = left + "px";
        tip.style.top = Math.max(0, Math.min(y, chartEl.clientHeight - th)) + "px";
      },
      hide: function () { tip.hidden = true; }
    };
  }

  function legend(el, items, title) {
    if (!el) return;
    clear(el);
    if (title) el.appendChild(h("span", title, "label"));
    items.forEach(function (it) {
      var item = h("span"), key = h("i");
      if (it.dash) key.className = "dash"; else key.style.borderTopColor = it.color;
      item.appendChild(key); item.appendChild(document.createTextNode(it.label)); el.appendChild(item);
    });
  }

  /* ---------- line panels sharing one crosshair ----------
     cfg.panels: [{title, series: function() -> [{label, color, values}], xTicks: [[index, label]], head: function(i) -> text}] */
  function panelChart(root, cfg) {
    var chartEl = cfg.el || root.querySelector(".chart"), grid = h("div", null, "panels" + (cfg.panels.length === 3 ? " three" : ""));
    chartEl.appendChild(grid);
    var tip = makeTip(chartEl), N = CB.points, hoverI = null, hoverP = null;
    var panels = cfg.panels.map(function (def) {
      var wrap = h("div", null, "panel");
      wrap.appendChild(h("div", def.title, "panel-title"));
      var svg = s("svg", { role: "img", tabindex: "0", "aria-label": def.title + ": " + cfg.aria + " Use the arrow keys to read values." }, wrap);
      grid.appendChild(wrap);
      var p = { def: def, wrap: wrap, svg: svg };
      svg.addEventListener("pointermove", function (ev) {
        var r = svg.getBoundingClientRect(), f = (ev.clientX - r.left - p.m.l) / (p.W - p.m.l - p.m.r);
        hover(Math.max(0, Math.min(N - 1, Math.round(f * (N - 1)))), p);
      });
      svg.addEventListener("pointerleave", function () { hover(null, null); });
      svg.addEventListener("focus", function () { hover(hoverI == null ? 50 : hoverI, p); });
      svg.addEventListener("blur", function () { hover(null, null); });
      svg.addEventListener("keydown", function (ev) {
        var step = ev.key === "ArrowRight" ? 1 : ev.key === "ArrowLeft" ? -1 : 0;
        if (!step) return;
        ev.preventDefault();
        hover(Math.max(0, Math.min(N - 1, (hoverI == null ? 50 : hoverI) + step * (ev.shiftKey ? 10 : 1))), p);
      });
      return p;
    });

    function draw() {
      panels.forEach(function (p) {
        var W = p.wrap.clientWidth; if (!W) return;
        var H = Math.round(Math.max(150, Math.min(210, W * 0.8))), m = { l: 30, r: 10, t: 8, b: 22 };
        p.W = W; p.H = H; p.m = m;
        var x = p.x = function (i) { return m.l + (W - m.l - m.r) * i / (N - 1); };
        var y = p.y = function (v) { return m.t + (H - m.t - m.b) * (1 - v / 100); };
        var svg = p.svg; clear(svg);
        svg.setAttribute("width", W); svg.setAttribute("height", H); svg.setAttribute("viewBox", "0 0 " + W + " " + H);
        s("path", { d: "M" + m.l + "," + y(100) + "V" + y(0) + "H" + (W - m.r), "class": "axis" }, svg);
        [0, 50, 100].forEach(function (v) {
          s("line", { x1: m.l - 4, x2: m.l, y1: y(v), y2: y(v), "class": "axis" }, svg);
          s("text", { x: m.l - 7, y: y(v), "class": "tick", "text-anchor": "end", "dominant-baseline": "central" }, svg).textContent = v;
        });
        p.def.xTicks.forEach(function (t, k, all) {
          s("line", { x1: x(t[0]), x2: x(t[0]), y1: y(0), y2: y(0) + 4, "class": "axis" }, svg);
          s("text", { x: x(t[0]), y: y(0) + 17, "class": "tick", "text-anchor": k === all.length - 1 ? "end" : "middle" }, svg).textContent = t[1];
        });
        p.series = p.def.series();
        p.series.forEach(function (sr) {
          var d = sr.values.map(function (v, i) { return (i ? "L" : "M") + x(i).toFixed(1) + "," + y(v).toFixed(1); }).join("");
          s("path", { d: d, fill: "none", stroke: sr.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
        });
        p.hair = s("line", { "class": "hair", y1: y(100), y2: y(0), visibility: "hidden" }, svg);
        p.dots = p.series.map(function (sr) { return s("circle", { r: 3.5, fill: sr.color, "class": "dot", visibility: "hidden" }, svg); });
        s("rect", { x: 0, y: 0, width: W, height: H, fill: "transparent" }, svg);
      });
      hover(hoverI, hoverP);
    }

    function hover(i, panel) {
      hoverI = i; hoverP = panel;
      var on = i != null;
      panels.forEach(function (p) {
        if (!p.hair) return;
        p.hair.setAttribute("visibility", on ? "visible" : "hidden");
        if (on) { p.hair.setAttribute("x1", p.x(i)); p.hair.setAttribute("x2", p.x(i)); }
        p.dots.forEach(function (dot, k) {
          dot.setAttribute("visibility", on ? "visible" : "hidden");
          if (on) { dot.setAttribute("cx", p.x(i)); dot.setAttribute("cy", p.y(p.series[k].values[i])); }
        });
      });
      if (!on || !panel || !panel.series) { tip.hide(); return; }
      var cr = chartEl.getBoundingClientRect(), sr = panel.svg.getBoundingClientRect();
      tip.show(panel.def.head(i), panel.series.slice().reverse().map(function (q) { return { color: q.color, label: q.label, value: Math.round(q.values[i]) + "%" }; }),
        sr.left - cr.left + panel.x(i), sr.top - cr.top + panel.m.t + 6);
    }

    onResize(grid, draw);
    draw();
    return { redraw: draw };
  }

  function teamSeries(prefix) {
    return function () {
      return CB.teams.filter(function (n) { return CB.jig.curves[prefix() + "|" + n]; })
        .map(function (n) { return { label: agents(n), color: CB.ramp[n], values: CB.jig.curves[prefix() + "|" + n] }; });
    };
  }

  /* ---------- x/y line chart ----------
     cfg: {height, x: {type, domain|values, ticks, fmt, title}, y: {type, domain, ticks, fmt, title},
           series: [{name, color, points: [[x, y]]}], ref: {points, label, at}, endLabel: function(series, lastY) -> text, head: function(x) -> text} */
  function scale(def, a, b) {
    if (def.type === "point") {
      var n = def.values.length, pad = (b - a) * 0.14;
      return function (v) { return a + pad + (b - a - 2 * pad) * def.values.indexOf(v) / (n - 1); };
    }
    var f = def.type === "log2" ? Math.log2 : function (v) { return v; }, d0 = f(def.domain[0]), d1 = f(def.domain[1]);
    return function (v) { return a + (b - a) * (f(v) - d0) / (d1 - d0); };
  }

  function xyChart(root, cfg) {
    var chartEl = root.querySelector(".chart"), svg = s("svg", { role: "img", "aria-label": cfg.aria || "" }, chartEl), tip = makeTip(chartEl);
    function draw() {
      var series = typeof cfg.series === "function" ? cfg.series() : cfg.series;
      var ref = typeof cfg.ref === "function" ? cfg.ref() : cfg.ref;
      var W = chartEl.clientWidth; if (!W) return;
      var H = cfg.height || 260, m = { l: 56, r: cfg.endLabel ? 58 : 16, t: 14, b: 44 };
      clear(svg); svg.setAttribute("width", W); svg.setAttribute("height", H); svg.setAttribute("viewBox", "0 0 " + W + " " + H);
      var X = scale(cfg.x, m.l, W - m.r), Y = scale(cfg.y, H - m.b, m.t), y0 = H - m.b;
      s("path", { d: "M" + m.l + "," + m.t + "V" + y0 + "H" + (W - m.r), "class": "axis" }, svg);
      cfg.y.ticks.forEach(function (v) {
        s("line", { x1: m.l - 4, x2: m.l, y1: Y(v), y2: Y(v), "class": "axis" }, svg);
        s("text", { x: m.l - 7, y: Y(v), "class": "tick", "text-anchor": "end", "dominant-baseline": "central" }, svg).textContent = cfg.y.fmt(v);
      });
      (cfg.x.ticks || cfg.x.values).forEach(function (v) {
        s("line", { x1: X(v), x2: X(v), y1: y0, y2: y0 + 4, "class": "axis" }, svg);
        s("text", { x: X(v), y: y0 + 17, "class": "tick", "text-anchor": "middle" }, svg).textContent = cfg.x.fmt ? cfg.x.fmt(v) : v;
      });
      s("text", { x: (m.l + W - m.r) / 2, y: H - 6, "class": "axis-title", "text-anchor": "middle" }, svg).textContent = cfg.x.title;
      s("text", { x: 0, y: 0, "class": "axis-title", "text-anchor": "middle", transform: "translate(11," + (m.t + y0) / 2 + ") rotate(-90)" }, svg).textContent = cfg.y.title;
      if (ref) {
        s("path", { d: ref.points.map(function (p, i) { return (i ? "L" : "M") + X(p[0]) + "," + Y(p[1]); }).join(""), "class": "ref" }, svg);
        if (ref.label) s("text", { x: X(ref.at[0]) + (ref.dx || 0), y: Y(ref.at[1]) + (ref.dy || 0), "class": "mark-label", "text-anchor": ref.anchor || "end" }, svg).textContent = ref.label;
      }
      series.forEach(function (sr) {
        s("path", { d: sr.points.map(function (p, i) { return (i ? "L" : "M") + X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1); }).join(""), fill: "none", stroke: sr.color, "stroke-width": 2, "stroke-linejoin": "round" }, svg);
        sr.points.forEach(function (p) { s("circle", { cx: X(p[0]), cy: Y(p[1]), r: 4, fill: sr.color, "class": "dot" }, svg); });
      });
      if (cfg.endLabel) {  // one label at the end of each line, nudged apart where lines end close together
        var ends = series.map(function (sr) { var p = sr.points[sr.points.length - 1]; return { sr: sr, x: X(p[0]), y: Y(p[1]), v: p[1] }; }).sort(function (a, b) { return a.y - b.y; });
        for (var k = 1; k < ends.length; k++) if (ends[k].y - ends[k - 1].y < 15) ends[k].y = ends[k - 1].y + 15;
        ends.forEach(function (e) { s("text", { x: e.x + 9, y: e.y, "class": "mark-label strong", "dominant-baseline": "central" }, svg).textContent = cfg.endLabel(e.sr, e.v); });
      }
      var xs = []; series.forEach(function (sr) { sr.points.forEach(function (p) { if (xs.indexOf(p[0]) < 0) xs.push(p[0]); }); });
      var hair = s("line", { "class": "hair", y1: m.t, y2: y0, visibility: "hidden" }, svg);
      var hit = s("rect", { x: 0, y: 0, width: W, height: H, fill: "transparent" }, svg);
      hit.addEventListener("pointermove", function (ev) {
        var r = svg.getBoundingClientRect(), px = ev.clientX - r.left, best = xs[0];
        xs.forEach(function (v) { if (Math.abs(X(v) - px) < Math.abs(X(best) - px)) best = v; });
        hair.setAttribute("visibility", "visible"); hair.setAttribute("x1", X(best)); hair.setAttribute("x2", X(best));
        var rows = [];
        series.forEach(function (sr) { sr.points.forEach(function (p) { if (p[0] === best) rows.push({ color: sr.color, label: sr.name, value: cfg.y.fmt(p[1], true), v: p[1] }); }); });
        rows.sort(function (a, b) { return b.v - a.v; });
        tip.show(cfg.head(best), rows, X(best), m.t + 4);
      });
      hit.addEventListener("pointerleave", function () { hair.setAttribute("visibility", "hidden"); tip.hide(); });
    }
    onResize(chartEl, draw);
    draw();
    return { redraw: draw };
  }

  /* ---------- bar chart ----------
     cfg: {height, items: [{label, short, value, color}], y: {domain, ticks, fmt, title}, value: function(v) -> text, ref: {value, label}} */
  function barChart(root, cfg) {
    var chartEl = root.querySelector(".chart"), svg = s("svg", { role: "img", "aria-label": cfg.aria || "" }, chartEl), tip = makeTip(chartEl);
    function draw() {
      var W = chartEl.clientWidth; if (!W) return;
      var H = cfg.height || 260, m = { l: 56, r: 16, t: 22, b: cfg.x ? 44 : 28 };
      clear(svg); svg.setAttribute("width", W); svg.setAttribute("height", H); svg.setAttribute("viewBox", "0 0 " + W + " " + H);
      var y0 = H - m.b, Y = scale({ domain: cfg.y.domain }, y0, m.t), slot = (W - m.l - m.r) / cfg.items.length, bw = Math.min(54, slot * 0.56);
      s("path", { d: "M" + m.l + "," + m.t + "V" + y0 + "H" + (W - m.r), "class": "axis" }, svg);
      cfg.y.ticks.forEach(function (v) {
        s("line", { x1: m.l - 4, x2: m.l, y1: Y(v), y2: Y(v), "class": "axis" }, svg);
        s("text", { x: m.l - 7, y: Y(v), "class": "tick", "text-anchor": "end", "dominant-baseline": "central" }, svg).textContent = cfg.y.fmt(v);
      });
      s("text", { x: 0, y: 0, "class": "axis-title", "text-anchor": "middle", transform: "translate(11," + (m.t + y0) / 2 + ") rotate(-90)" }, svg).textContent = cfg.y.title;
      if (cfg.x) s("text", { x: (m.l + W - m.r) / 2, y: H - 6, "class": "axis-title", "text-anchor": "middle" }, svg).textContent = cfg.x;
      if (cfg.ref) {
        s("line", { x1: m.l, x2: W - m.r, y1: Y(cfg.ref.value), y2: Y(cfg.ref.value), "class": "ref" }, svg);
        s("text", { x: W - m.r, y: Y(cfg.ref.value) - 7, "class": "mark-label", "text-anchor": "end" }, svg).textContent = cfg.ref.label;
      }
      cfg.items.forEach(function (it, i) {
        var cx = m.l + slot * (i + 0.5), top = Y(it.value);
        var bar = s("rect", { x: cx - bw / 2, y: top, width: bw, height: Math.max(0, y0 - top), fill: it.color }, svg);
        s("text", { x: cx, y: top - 7, "class": "mark-label strong", "text-anchor": "middle" }, svg).textContent = cfg.value(it.value);
        s("text", { x: cx, y: y0 + 17, "class": "tick", "text-anchor": "middle" }, svg).textContent = slot < 104 && it.short ? it.short : it.label;
        var hit = s("rect", { x: m.l + slot * i, y: m.t, width: slot, height: y0 - m.t, fill: "transparent" }, svg);
        hit.addEventListener("pointermove", function () { bar.setAttribute("opacity", 0.78); tip.show(it.tip || it.label, [{ color: it.color, label: cfg.y.title, value: cfg.value(it.value) }], cx + bw / 2 - 8, m.t); });
        hit.addEventListener("pointerleave", function () { bar.removeAttribute("opacity"); tip.hide(); });
      });
    }
    onResize(chartEl, draw);
    draw();
  }

  /* ---------- scatter with a picture at each point and a dashed least-squares line ----------
     cfg: {points: [{name, x, y, img}], iw, ih, x: {domain, ticks, fmt, title}, y: {...}, r} */
  function scatterChart(root, cfg) {
    var chartEl = root.querySelector(".chart"), svg = s("svg", { role: "img", "aria-label": cfg.aria || "" }, chartEl), tip = makeTip(chartEl);
    function draw() {
      var W = chartEl.clientWidth; if (!W) return;
      var H = cfg.height || 300, m = { l: 56, r: 16, t: 14, b: 44 };
      clear(svg); svg.setAttribute("width", W); svg.setAttribute("height", H); svg.setAttribute("viewBox", "0 0 " + W + " " + H);
      var y0 = H - m.b, X = scale({ domain: cfg.x.domain }, m.l, W - m.r), Y = scale({ domain: cfg.y.domain }, y0, m.t);
      s("path", { d: "M" + m.l + "," + m.t + "V" + y0 + "H" + (W - m.r), "class": "axis" }, svg);
      cfg.y.ticks.forEach(function (v) {
        s("line", { x1: m.l - 4, x2: m.l, y1: Y(v), y2: Y(v), "class": "axis" }, svg);
        s("text", { x: m.l - 7, y: Y(v), "class": "tick", "text-anchor": "end", "dominant-baseline": "central" }, svg).textContent = cfg.y.fmt(v);
      });
      cfg.x.ticks.forEach(function (v) {
        s("line", { x1: X(v), x2: X(v), y1: y0, y2: y0 + 4, "class": "axis" }, svg);
        s("text", { x: X(v), y: y0 + 17, "class": "tick", "text-anchor": "middle" }, svg).textContent = cfg.x.fmt ? cfg.x.fmt(v) : v;
      });
      s("text", { x: (m.l + W - m.r) / 2, y: H - 6, "class": "axis-title", "text-anchor": "middle" }, svg).textContent = cfg.x.title;
      s("text", { x: 0, y: 0, "class": "axis-title", "text-anchor": "middle", transform: "translate(11," + (m.t + y0) / 2 + ") rotate(-90)" }, svg).textContent = cfg.y.title;
      var n = cfg.points.length, mx = 0, my = 0, sxy = 0, sxx = 0;
      cfg.points.forEach(function (p) { mx += p.x / n; my += p.y / n; });
      cfg.points.forEach(function (p) { sxy += (p.x - mx) * (p.y - my); sxx += (p.x - mx) * (p.x - mx); });
      var k = sxy / sxx, c = my - k * mx, xa = Math.min.apply(null, cfg.points.map(function (p) { return p.x; })), xb = Math.max.apply(null, cfg.points.map(function (p) { return p.x; }));
      s("line", { x1: X(xa), y1: Y(k * xa + c), x2: X(xb), y2: Y(k * xb + c), "class": "ref" }, svg);
      s("text", { x: W - m.r, y: y0 - 10, "class": "mark-label halo", "text-anchor": "end" }, svg).textContent = "r = " + cfg.r.toFixed(2);
      cfg.points.forEach(function (p) {
        var cx = X(p.x), cy = Y(p.y), above = p.labelAbove;
        s("rect", { x: cx - cfg.iw / 2 - 2, y: cy - cfg.ih / 2 - 2, width: cfg.iw + 4, height: cfg.ih + 4, fill: "#ffffff" }, svg);
        s("image", { href: p.img, x: cx - cfg.iw / 2, y: cy - cfg.ih / 2, width: cfg.iw, height: cfg.ih, preserveAspectRatio: "xMidYMid slice" }, svg);
        if (cfg.frame) s("rect", { x: cx - cfg.iw / 2, y: cy - cfg.ih / 2, width: cfg.iw, height: cfg.ih, fill: "none", stroke: "#11161d", "stroke-width": 1 }, svg);
        s("text", { x: cx, y: above ? cy - cfg.ih / 2 - 7 : cy + cfg.ih / 2 + 15, "class": "mark-label halo", "text-anchor": "middle" }, svg).textContent = p.name;
        var hit = s("rect", { x: cx - cfg.iw / 2 - 6, y: cy - cfg.ih / 2 - 6, width: cfg.iw + 12, height: cfg.ih + 12, fill: "transparent" }, svg);
        hit.addEventListener("pointermove", function () { tip.show(p.name, [{ label: cfg.x.title, value: cfg.x.tip(p.x) }, { label: cfg.y.title, value: cfg.y.tip(p.y) }], cx + cfg.iw / 2, cy - 20); });
        hit.addEventListener("pointerleave", function () { tip.hide(); });
      });
    }
    onResize(chartEl, draw);
    draw();
  }

  /* ---------- size switches ---------- */
  function seg(root, attr, fn) {
    var buttons = root.querySelectorAll(".seg button");
    buttons.forEach(function (b) {
      b.addEventListener("click", function () {
        buttons.forEach(function (o) { o.setAttribute("aria-pressed", String(o === b)); });
        fn(b.getAttribute(attr));
      });
    });
  }
  function fig(id) { return document.getElementById(id); }
  var pct = function (v) { return v + "%"; };
  var half = [[0, "0"], [50, "50"], [100, "100"]];

  /* ---------- figures ---------- */
  var f;

  // progress on jigsaws, one panel per model
  if ((f = fig("fig-progress"))) {
    var size = "all";
    legend(f.querySelector(".legend"), CB.teams.map(function (n, i) { return { color: CB.ramp[n], label: i === CB.teams.length - 1 ? agents(n) : String(n) }; }), "Team size");
    var progress = panelChart(f, {
      aria: "share of correct pieces over time, one line per team size.",
      panels: MODELS.map(function (m) {
        return { title: CB.models[m], xTicks: half, series: teamSeries(function () { return m + "|" + size; }), head: function (i) { return CB.models[m] + " · " + i + "% of the time limit"; } };
      })
    });
    // the same panels for 3D structures, plain and with heavy bricks (teams of 4, 8 and 16); the size buttons drive
    // every row: 36, 144 and 324 are pieces for puzzles and bricks for 3D; 9 exists only for puzzles
    var rows3d = ["plain", "weighted"].map(function (task) {
      var el = document.getElementById("rows-" + task);
      if (!el) return null;
      return panelChart(f, {
        el: el, aria: "share of the structure built correctly over time, one line per team size.",
        panels: MODELS.map(function (m) {
          return { title: CB.models[m], xTicks: half,
            series: function () {
              var sz = size === "9" ? "all" : size;
              return [4, 8, 16].filter(function (n) { return CB.bricks.curves[task + "|" + m + "|" + sz + "|" + n]; })
                .map(function (n) { return { label: agents(n), color: CB.ramp[n], values: CB.bricks.curves[task + "|" + m + "|" + sz + "|" + n] }; });
            },
            head: function (i) { return CB.models[m] + " \u00b7 " + i + "% of the time limit"; } };
        })
      });
    }).filter(Boolean);
    function labelRows() {
      var all = size === "all", none = size === "9";
      var set = function (id, text) { var e = document.getElementById(id); if (e) e.textContent = text; };
      set("label-puzzles", "Puzzles" + (all ? ", all sizes combined" : ", " + size + " pieces"));
      set("label-plain", "3D structures" + (all ? ", all sizes combined" : ", " + size + " bricks"));
      set("label-weighted", "3D structures with heavy bricks" + (all ? ", all sizes combined" : ", " + size + " bricks"));
      ["label-plain", "rows-plain", "label-weighted", "rows-weighted"].forEach(function (id) { var e = document.getElementById(id); if (e) e.hidden = none; });
      var note = document.getElementById("rows-note"); if (note) note.hidden = !none;
    }
    seg(f, "data-size", function (v) { size = v; progress.redraw(); labelRows(); rows3d.forEach(function (r) { r.redraw(); }); });
    labelRows();
  }

  // progress by puzzle size, mean over models
  if ((f = fig("fig-bysize"))) {
    legend(f.querySelector(".legend"), CB.teams.map(function (n, i) { return { color: CB.ramp[n], label: i === CB.teams.length - 1 ? agents(n) : String(n) }; }), "Team size");
    panelChart(f, {
      aria: "share of correct pieces over time, one line per team size.",
      panels: ["9", "36", "144", "324"].map(function (p) {
        var T = CB.jig.limitMin[p];
        return { title: p + " pieces", xTicks: [[0, "0"], [50, String(T / 2)], [100, T + " min"]], series: teamSeries(function () { return "mean|" + p; }),
          head: function (i) { return p + " pieces · " + (T * i / 100).toFixed(T < 20 ? 1 : 0) + " min"; } };
      })
    });
  }

  // speedup over one agent
  if ((f = fig("fig-speedup"))) {
    legend(f.querySelector(".legend"), MAIN.map(function (m) { return { color: CB.modelColor[m], label: CB.models[m] }; }).concat([{ dash: true, label: "Linear scaling" }]));
    var spSize = "all";
    var sp = xyChart(f, {
      aria: "Speedup over one agent by team size for three models, against linear scaling.",
      x: { type: "log2", domain: [1, 32], ticks: [1, 2, 4, 8, 16, 32], title: "Team size (agents)" },
      y: { type: "log2", domain: [1, 32], ticks: [1, 2, 4, 8, 16, 32], fmt: function (v, full) { return full ? times(v) : v + "×"; }, title: "Speedup" },
      series: function () { return MAIN.map(function (m) { return { name: CB.models[m], color: CB.modelColor[m], points: CB.jig.speedupBySize[spSize][m] }; }).filter(function (sr) { return sr.points.length; }); },
      ref: function () { return spSize === "324" ? null : { points: [[1, 1], [32, 32]] }; },
      endLabel: function (sr, v) { return times(v); },
      head: agents
    });
    seg(f, "data-size", function (v) {
      spSize = v; sp.redraw();
      var t = document.getElementById("speedup-size"); if (t) t.textContent = v === "all" ? "(all sizes combined)" : "(" + v + "-piece jigsaw)"; if (t && t.previousSibling) t.previousSibling.textContent = v === "324" ? "Speedup over the smallest team that gets halfway " : "Speedup over one agent ";
    });
  }


  // speedup from each doubling
  if ((f = fig("fig-doubling"))) {
    barChart(f, {
      aria: "Median speedup from each doubling of the team.",
      items: CB.jig.doubling.map(function (d) { return { label: d.from + " → " + d.to, tip: "From " + d.from + " to " + agents(d.to), value: d.median, color: BAR }; }),
      y: { domain: [1, 2.12], ticks: [1, 1.5, 2], fmt: function (v) { return v + "×"; }, title: "Speedup from doubling" },
      x: "Doubling the team (agents)",
      value: function (v) { return times(v, 2); },
      ref: { value: 2, label: "Linear scaling" }
    });
  }

  // final correctness on the 324-piece puzzle
  if ((f = fig("fig-final324"))) {
    legend(f.querySelector(".legend"), MAIN.map(function (m) { return { color: CB.modelColor[m], label: CB.models[m] }; }));
    xyChart(f, {
      aria: "Correct pieces at the end of 324-piece puzzles by team size.",
      x: { type: "log2", domain: [1, 32], ticks: [1, 2, 4, 8, 16, 32], title: "Team size (agents)" },
      y: { domain: [0, 100], ticks: [0, 25, 50, 75, 100], fmt: function (v, full) { return full ? Math.round(v) + "%" : v; }, title: "Correct pieces at the end (%)" },
      series: MAIN.map(function (m) { return { name: CB.models[m], color: CB.modelColor[m], points: CB.jig.final[m + "|324"] }; }),
      head: agents
    });
  }

  // pieces placed per agent per minute
  if ((f = fig("fig-crowding"))) {
    var sizes = [["144", PLAIN, "144 pieces"], ["324", "#483e8c", "324 pieces"]];
    legend(f.querySelector(".legend"), sizes.map(function (z) { return { color: z[1], label: z[2] }; }));
    xyChart(f, {
      aria: "Pieces placed per agent per minute by team size.",
      x: { type: "log2", domain: [1, 32], ticks: [1, 2, 4, 8, 16, 32], title: "Team size (agents)" },
      y: { domain: [0, 2], ticks: [0, 1, 2], fmt: function (v, full) { return full ? v.toFixed(2) : v; }, title: "Pieces per agent per minute" },
      series: sizes.map(function (z) { return { name: z[2], color: z[1], points: CB.teams.map(function (n, i) { return [n, CB.crowding[z[0]].perAgentMin[i]]; }) }; }),
      head: agents
    });
  }

  // 3D structures: speedup over 4 agents, plain vs weighted
  if ((f = fig("fig-speed3d"))) {
    var tasks = [["plain", PLAIN, "Plain"], ["weighted", WEIGHTED, "Heavy bricks"]];
    legend(f.querySelector(".legend"), tasks.map(function (t) { return { color: t[1], label: t[2] }; }));
    xyChart(f, {
      aria: "Speedup over 4 agents on 3D structures, with and without heavy bricks.",
      x: { type: "point", values: [4, 8, 16], title: "Team size (agents)" },
      y: { domain: [0.9, 2.1], ticks: [1, 1.5, 2], fmt: function (v, full) { return full ? times(v, 2) : v + "×"; }, title: "Speedup over 4 agents" },
      series: tasks.map(function (t) { return { name: t[2], color: t[1], points: [4, 8, 16].map(function (n, i) { return [n, CB.bricks.speedup[t[0]][i]]; }) }; }),
      endLabel: function (sr, v) { return times(v, 2); },
      head: agents
    });
  }

  // delay from heavy bricks by team size
  if ((f = fig("fig-delay"))) {
    var levels = [["25", LIGHT, "25% heavy bricks"], ["50", HEAVY, "50% heavy bricks"]];
    legend(f.querySelector(".legend"), levels.map(function (l) { return { color: l[1], label: l[2] }; }));
    xyChart(f, {
      aria: "Delay from heavy bricks by team size.",
      x: { type: "point", values: [4, 8, 16], title: "Team size (agents)" },
      y: { domain: [0.9, 2.1], ticks: [1, 1.5, 2], fmt: function (v, full) { return full ? times(v, 2) : v + "×"; }, title: "Slowdown from heavy bricks" },
      series: levels.map(function (l) { return { name: l[2], color: l[1], points: [4, 8, 16].map(function (n, i) { return [n, CB.bricks.delay.byTeam[l[0]][i]]; }) }; }),
      endLabel: function (sr, v) { return times(v); },
      head: agents
    });
  }

  // what makes a build hard
  if ((f = fig("fig-hard-puzzles"))) {
    scatterChart(f, {
      aria: "Final correctness on large puzzles against the spatial colour autocorrelation of each picture.",
      points: CB.difficulty.puzzles.map(function (p) { return { name: p.name, x: p.x, y: p.y, img: "img/puzzle_" + p.key + "_36.jpg" }; }),
      iw: 34, ih: 34, frame: true, r: CB.difficulty.puzzlesR,
      x: { domain: [0.36, 0.92], ticks: [0.4, 0.6, 0.8], title: "Spatial color autocorrelation", tip: function (v) { return v.toFixed(2); } },
      y: { domain: [34, 100], ticks: [40, 60, 80, 100], fmt: String, title: "Correct pieces (%)", tip: function (v) { return Math.round(v) + "%"; } }
    });
  }
  if ((f = fig("fig-hard-designs"))) {
    scatterChart(f, {
      aria: "Speedup from 4 to 16 agents against the perimeter per layer of each design.",
      points: CB.difficulty.designs.map(function (p) { return { name: p.name, x: p.x, y: p.y, img: "img/design_" + p.key + "_144.jpg", labelAbove: p.key === "village" }; }),
      iw: 52, ih: 40, r: CB.difficulty.designsR,
      x: { domain: [12, 88], ticks: [20, 40, 60, 80], title: "Perimeter per layer (studs)", tip: function (v) { return Math.round(v) + " studs"; } },
      y: { domain: [0.4, 1.85], ticks: [0.5, 1, 1.5], fmt: function (v) { return v + "×"; }, title: "Speedup, 4 to 16 agents", tip: function (v) { return times(v, 2); } }
    });
  }

  // behaviours
  function modelBars(id, values, title, top, ticks) {
    var el = fig(id); if (!el) return;
    barChart(el, {
      aria: title + " by model.", height: 230,
      items: MODELS.map(function (m) { return { label: CB.models[m], short: SHORT[m], value: values[m], color: CB.modelColor[m] }; }),
      y: { domain: [0, top], ticks: ticks, fmt: String, title: title },
      value: function (v) { return Math.round(v) + "%"; }
    });
  }
  modelBars("fig-helping", CB.behavior.helping, "Time spent helping (%)", 56, [0, 25, 50]);
  modelBars("fig-retries", CB.behavior.retries, "Failed heavy lifts (%)", 29, [0, 10, 20]);

  /* ---------- results table ---------- */
  (function () {
    var table = fig("results-table"); if (!table) return;
    var groups = [["Puzzles (pieces)", [36, 144, 324]], ["Plain 3D structures (bricks)", [36, 144, 324]], ["3D structures with heavy bricks", [36, 144, 324]]];
    var thead = h("thead"), r1 = h("tr"), r2 = h("tr");
    r1.appendChild(h("th")); r2.appendChild(h("th", "Model"));
    groups.forEach(function (g, gi) {
      var th = h("th"); th.colSpan = 3; th.scope = "colgroup"; th.appendChild(h("span", g[0])); if (gi) th.className = "gap"; r1.appendChild(th);
      g[1].forEach(function (z, zi) { var c = h("th", String(z), gi && zi === 0 ? "gap" : ""); c.scope = "col"; r2.appendChild(c); });
    });
    thead.appendChild(r1); thead.appendChild(r2); table.appendChild(thead);
    var best = CB.overall.gpt.map(function (_, j) { return Math.max.apply(null, MODELS.map(function (m) { return CB.overall[m][j][1]; })); });
    var tbody = h("tbody");
    MODELS.forEach(function (m) {
      var tr = h("tr"), name = h("th"), sw = h("i"); name.scope = "row"; sw.style.background = CB.modelColor[m];
      name.appendChild(sw); name.appendChild(document.createTextNode(CB.models[m])); tr.appendChild(name);
      CB.overall[m].forEach(function (pair, j) {
        var td = h("td", null, j === 3 || j === 6 ? "gap" : "");
        td.appendChild(h("span", String(pair[1]), pair[1] === best[j] ? "c best" : "c"));
        td.appendChild(h("span", pair[0] + "% solved", "s"));
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
  })();

  /* ---------- task gallery: one switch per row of pictures ---------- */
  document.querySelectorAll(".gallery").forEach(function (g) {
    seg(g, "data-size", function (v) {
      g.querySelectorAll("img[data-key]").forEach(function (img) { img.src = "img/" + g.getAttribute("data-kind") + "_" + img.getAttribute("data-key") + "_" + v + ".jpg"; });
    });
  });
})();
