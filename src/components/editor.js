// Target editor: tap to add an arrow, drag to move it, with a loupe because a
// fingertip hides exactly the spot being marked. Coordinates are the 900 x 900
// canonical face; the 1-ring outer edge has radius 405.
const SIZE = 900, C = 450, OUTER = 405;
const HOME = [25, 25, 850];
const COLORS = { 1: "#FFFFFF", 2: "#FFFFFF", 3: "#23282B", 4: "#23282B", 5: "#2C9BD6", 6: "#2C9BD6", 7: "#E5352D", 8: "#E5352D", 9: "#FFD520", 10: "#FFD520" };
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

// A small copy for the history. It is removed again if the end is not saved.
async function keepPhoto(id, url) {
  try {
    const bytes = await shrink(url, 720, 0.78);
    await withDb(["photos"], "readwrite", (s) => { s.photos.put(bytes, id); });
  } catch { /* the end itself is saved without its photo */ }
}

function createEditor(root) {
  const $ = (s) => root.querySelector(s);
  const stage = $(".stage"), marks = $(".marks"), loupe = $(".loupe"), hair = $(".hair");
  const photo = $(".photo"), overlay = $(".overlay"), face = $(".face"), note = $(".note"), tools = $(".tools");

  const ed = { rev: null, data: {}, send: null, pts: [], tf: [0, 0, 1], sel: -1, view: HOME, photoOn: true, align: false, undo: [], drag: null };
  let noteTimer = 0, sendTimer = 0;

  const unit = () => ed.view[2] / (stage.clientWidth || 360); // canonical units per screen px
  const at = (e) => {
    const box = stage.getBoundingClientRect(), k = ed.view[2] / box.width;
    return [ed.view[0] + (e.clientX - box.left) * k, ed.view[1] + (e.clientY - box.top) * k];
  };
  const say = (text, ms = 2200) => {
    clearTimeout(noteTimer);
    note.textContent = text;
    if (ms) noteTimer = setTimeout(() => { note.textContent = ""; hint(); }, ms);
  };
  const hint = () => {
    if (ed.align) note.textContent = ed.data.labels.align_hint;
    else note.textContent = ed.pts.length ? "" : ed.data.labels.tap_hint;
  };
  const snapshot = () => ({ pts: ed.pts.map((p) => [...p]), tf: [...ed.tf], sel: ed.sel });
  const restore = (s) => { ed.pts = s.pts; ed.tf = s.tf; ed.sel = Math.min(s.sel, s.pts.length - 1); };
  const remember = (s) => { ed.undo.push(s); if (ed.undo.length > 40) ed.undo.shift(); };
  const commit = () => {
    clearTimeout(sendTimer); sendTimer = 0;
    const round = (v) => Math.round(v * 100) / 100;
    ed.send("value", { rev: ed.rev, points: ed.pts.map((p) => p.map(round)), tf: [round(ed.tf[0]), round(ed.tf[1]), Math.round(ed.tf[2] * 1e5) / 1e5] });
  };

  // Holding an arrow key repeats quickly; send one update when it settles.
  const commitSoon = () => { clearTimeout(sendTimer); sendTimer = setTimeout(commit, 250); };

  function drawFace() {
    const min = ed.data.min_score, solid = [], lines = [];
    for (let s = min; s <= 10; s++) {
      const r = OUTER * (11 - s) / 10, line = s === 3 || s === 4 ? "#C9CED1" : "#23282B";
      solid.push(`<circle cx="${C}" cy="${C}" r="${r}" fill="${COLORS[s]}" stroke="${line}" stroke-width="1.6"/>`);
      lines.push(`<circle cx="${C}" cy="${C}" r="${r}"/>`);
    }
    const inner = `<circle cx="${C}" cy="${C}" r="${OUTER * 0.05}"/>`;
    face.innerHTML = solid.join("") + `<g fill="none" stroke="#23282B" stroke-width="1.2">${inner}</g>`;
    overlay.innerHTML = `<g fill="none" stroke="#000" stroke-opacity=".55" stroke-width="3.4">${lines.join("")}${inner}</g><g fill="none" stroke="#fff" stroke-width="1.3">${lines.join("")}${inner}</g>`;
  }

  function draw() {
    const [vx, vy, vw] = ed.view, u = unit();
    stage.setAttribute("viewBox", `${vx} ${vy} ${vw} ${vw}`);
    stage.setAttribute("aria-label", ed.data.labels.aria);
    const showPhoto = Boolean(ed.data.photo) && ed.photoOn;
    photo.style.display = overlay.style.display = showPhoto ? "" : "none";
    face.style.display = showPhoto ? "none" : "";
    photo.setAttribute("transform", `translate(${C + ed.tf[0]} ${C + ed.tf[1]}) scale(${ed.tf[2]}) translate(${-C} ${-C})`);
    marks.innerHTML = ed.pts.map(([x, y], i) => {
      const r = 10 * u, color = i === ed.sel ? "#FF7A00" : "#111827";
      const tx = x + 15 * u, ty = y - 13 * u;
      return `<g><circle cx="${x}" cy="${y}" r="${r}" fill="#fff" fill-opacity=".18" stroke="#fff" stroke-width="${5 * u}"/>`
        + `<circle cx="${x}" cy="${y}" r="${r}" fill="none" stroke="${color}" stroke-width="${2.6 * u}"/>`
        + `<circle cx="${x}" cy="${y}" r="${1.9 * u}" fill="${color}" stroke="#fff" stroke-width="${0.9 * u}"/>`
        + `<circle cx="${tx}" cy="${ty}" r="${8.5 * u}" fill="${color}" stroke="#fff" stroke-width="${1.2 * u}"/>`
        + `<text x="${tx}" y="${ty + 4 * u}" text-anchor="middle" font-size="${11.5 * u}" font-weight="700" font-family="sans-serif" fill="#fff">${i + 1}</text></g>`;
    }).join("");
    root.classList.toggle("aligning", ed.align);
    drawTools();
    if (!noteTimer || !note.textContent) hint();
  }

  function drawLoupe(point, event) {
    if (!point) { loupe.classList.remove("on"); return; }
    const span = 40 * unit(), [x, y] = point;
    const box = stage.getBoundingClientRect(), left = event && event.clientX - box.left > box.width / 2;
    loupe.classList.add("on");
    loupe.classList.toggle("left", Boolean(left));
    loupe.classList.toggle("right", !left);
    loupe.setAttribute("viewBox", `${x - span / 2} ${y - span / 2} ${span} ${span}`);
    const a = span * 0.04, b = span * 0.22, d = `M${x - b} ${y}H${x - a}M${x + a} ${y}H${x + b}M${x} ${y - b}V${y - a}M${x} ${y + a}V${y + b}`;
    hair.innerHTML = `<path d="${d}" stroke="#fff" stroke-width="${span * 0.035}"/><path d="${d}" stroke="#111827" stroke-width="${span * 0.014}"/>`;
  }

  function drawTools() {
    const L = ed.data.labels, list = [];
    const add = (id, label, options = {}) => list.push({ id, label, ...options });
    if (ed.align) {
      add("smaller", "−", { aria: L.smaller });
      add("bigger", "+", { aria: L.bigger });
      add("undo", L.undo, { off: !ed.undo.length });
      add("align", L.done, { on: true });
    } else {
      if (ed.data.photo) add("photo", ed.photoOn ? L.face : L.photo);
      if (ed.data.photo && ed.photoOn) add("align", L.align);
      add("zoom", ed.view === HOME ? L.zoom : L.full, { on: ed.view !== HOME });
      add("undo", L.undo, { off: !ed.undo.length });
      add("remove", L.remove, { off: ed.sel < 0 });
    }
    const state = JSON.stringify(list);
    if (tools.dataset.state === state) return; // keeps keyboard focus on the button
    const focused = root.getRootNode().activeElement?.dataset?.id;
    tools.dataset.state = state;
    tools.replaceChildren(...list.map((t) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = t.label;
      b.dataset.id = t.id;
      b.disabled = Boolean(t.off);
      if (t.aria) b.setAttribute("aria-label", t.aria);
      if (t.on !== undefined) b.setAttribute("aria-pressed", String(t.on));
      return b;
    }));
    if (focused) tools.querySelector(`[data-id="${focused}"]`)?.focus();
  }

  function scalePhoto(factor) {
    remember(snapshot());
    ed.tf = [ed.tf[0] * factor, ed.tf[1] * factor, ed.tf[2] * factor];
    ed.pts = ed.pts.map(([x, y]) => [clamp(C + (x - C) * factor, 0, SIZE), clamp(C + (y - C) * factor, 0, SIZE)]);
    commit();
  }

  function zoomIn() {
    let cx = C, cy = C, width = 380;
    if (ed.sel >= 0) [cx, cy] = ed.pts[ed.sel];
    else if (ed.pts.length) {
      const xs = ed.pts.map((p) => p[0]), ys = ed.pts.map((p) => p[1]);
      const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
      cx = (x0 + x1) / 2; cy = (y0 + y1) / 2;
      width = clamp(Math.max(x1 - x0, y1 - y0) * 1.5, 260, 600);
    }
    ed.view = [clamp(cx - width / 2, HOME[0], HOME[0] + HOME[2] - width), clamp(cy - width / 2, HOME[1], HOME[1] + HOME[2] - width), width];
  }

  function removeSelected() {
    if (ed.sel < 0) return;
    remember(snapshot());
    ed.pts.splice(ed.sel, 1);
    ed.sel = -1;
    commit();
  }

  tools.addEventListener("click", (e) => {
    const id = e.target.closest("button")?.dataset.id;
    if (!id) return;
    if (id === "photo") ed.photoOn = !ed.photoOn;
    if (id === "align") { ed.align = !ed.align; ed.sel = -1; ed.view = HOME; clearTimeout(noteTimer); noteTimer = 0; note.textContent = ""; }
    if (id === "zoom") { if (ed.view === HOME) zoomIn(); else ed.view = HOME; }
    if (id === "undo" && ed.undo.length) { restore(ed.undo.pop()); commit(); }
    if (id === "remove") removeSelected();
    if (id === "smaller") scalePhoto(1 / 1.01);
    if (id === "bigger") scalePhoto(1.01);
    draw();
  });

  stage.addEventListener("pointerdown", (e) => {
    if (!e.isPrimary || e.button > 0 || ed.drag) return;
    e.preventDefault();
    stage.focus({ preventScroll: true });
    try { stage.setPointerCapture(e.pointerId); } catch { /* synthetic events have no active pointer */ }
    const p = at(e), before = snapshot();
    if (ed.align) { ed.drag = { kind: "photo", from: p, before }; return; }
    let hit = -1, best = 20 * unit();
    ed.pts.forEach(([x, y], i) => { const d = Math.hypot(x - p[0], y - p[1]); if (d < best) { best = d; hit = i; } });
    if (hit < 0) {
      if (ed.pts.length >= ed.data.max) { ed.sel = -1; say(ed.data.labels.full_hint); draw(); return; }
      ed.pts.push([clamp(p[0], 0, SIZE), clamp(p[1], 0, SIZE)]);
      hit = ed.pts.length - 1;
      ed.drag = { kind: "mark", index: hit, from: p, origin: [...ed.pts[hit]], before, moved: true };
      drawLoupe(ed.pts[hit], e);
    } else {
      ed.drag = { kind: "mark", index: hit, from: p, origin: [...ed.pts[hit]], before, moved: false };
    }
    ed.sel = hit;
    draw();
  });

  stage.addEventListener("pointermove", (e) => {
    if (!ed.drag || !e.isPrimary) return;
    const p = at(e), dx = p[0] - ed.drag.from[0], dy = p[1] - ed.drag.from[1];
    if (ed.drag.kind === "photo") {
      ed.drag.moved = true;
      ed.tf = [ed.drag.before.tf[0] + dx, ed.drag.before.tf[1] + dy, ed.drag.before.tf[2]];
      ed.pts = ed.drag.before.pts.map(([x, y]) => [clamp(x + dx, 0, SIZE), clamp(y + dy, 0, SIZE)]);
    } else {
      if (!ed.drag.moved && Math.hypot(dx, dy) < 4 * unit()) return; // a tap only selects
      ed.drag.moved = true;
      const o = ed.drag.origin;
      ed.pts[ed.drag.index] = [clamp(o[0] + dx, 0, SIZE), clamp(o[1] + dy, 0, SIZE)];
      drawLoupe(ed.pts[ed.drag.index], e);
    }
    draw();
  });

  const finish = (cancelled) => () => {
    if (!ed.drag) return;
    const { before, moved } = ed.drag;
    ed.drag = null;
    drawLoupe(null);
    if (cancelled) restore(before);
    else if (moved) { remember(before); commit(); }
    draw();
  };
  stage.addEventListener("pointerup", finish(false));
  stage.addEventListener("pointercancel", finish(true));

  stage.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 10 : 1;
    const move = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key];
    if (move && ed.sel >= 0) {
      remember(snapshot());
      const [x, y] = ed.pts[ed.sel];
      ed.pts[ed.sel] = [clamp(x + move[0], 0, SIZE), clamp(y + move[1], 0, SIZE)];
      commitSoon();
    } else if (e.key === "Enter") {
      if (ed.pts.length >= ed.data.max) say(ed.data.labels.full_hint);
      else { remember(snapshot()); ed.pts.push([C, C]); ed.sel = ed.pts.length - 1; commit(); }
    } else if ((e.key === "Delete" || e.key === "Backspace") && ed.sel >= 0) removeSelected();
    else if (e.key === " " && ed.pts.length) ed.sel = (ed.sel + 1) % ed.pts.length;
    else return;
    e.preventDefault();
    e.stopPropagation(); // Streamlit has single-key shortcuts of its own
    draw();
  });

  stage.addEventListener("blur", () => { if (sendTimer) commit(); });

  new ResizeObserver(() => { if (ed.data.labels) draw(); }).observe(stage);

  ed.update = (data, send) => {
    const fresh = data.rev !== ed.rev;
    if (fresh) { clearTimeout(sendTimer); sendTimer = 0; }
    ed.send = send;
    ed.data = data;
    if (fresh) {
      Object.assign(ed, { rev: data.rev, pts: data.points.map((p) => [...p]), tf: [...data.tf], sel: -1, view: HOME, photoOn: true, align: false, undo: [], drag: null });
      clearTimeout(noteTimer); noteTimer = 0; note.textContent = "";
      if (data.photo) photo.setAttribute("href", data.photo); else photo.removeAttribute("href");
      if (data.photo && data.save_as) keepPhoto(data.save_as, data.photo);
    }
    drawFace();
    draw();
  };
  return ed;
}

export default function (component) {
  const root = component.parentElement.querySelector(".editor");
  root.__editor ??= createEditor(root);
  root.__editor.update(component.data, component.setStateValue);
}
