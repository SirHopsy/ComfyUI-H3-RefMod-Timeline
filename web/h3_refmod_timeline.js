// H3 RefMod Timeline - the timeline editor on the node.
//
// The editor lives in one DOM widget; everything it edits is saved as JSON in the node's (hidden) `timeline`
// widget, which is what Python reads (state.py documents the shape, it is the earlier node's shape + `mod` on cast).
//
// RefMods: the node watches the Load H3 RefMods node wired to `mods` and lists every loaded RefMod as a character
// you can name. Each scene has a tickbox per character; the tickbox label IS the character's name and follows it as
// you type.

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE = "H3RefModTimeline";
const MAX_SCENES = 12;
const DEFAULT_SCENE = () => ({ length: 5, words: "", cast: [], dialogue: [], picture: null, fit: "cut", picmode: "swap", x: 0.5, y: 0.5,
  cut: false, keep: false, off: false });

// The Video style list comes from Python (prompts.STYLES, sent as the timeline input's `h3_styles` option), so the two
// never drift apart. This fallback only shows until the node definition is read.
let STYLES = [["live_action", "Live-action, cinematic"]];
const PROMPT_FIELDS = [
  ["world", "Scene", "e.g. A cozy sunlit cafe interior in soft morning daylight, warm tones, shallow depth of field. Applies to every scene.", 3],
  ["soundscape", "Ambient", "e.g. Low cafe chatter, cups clinking, soft rain against the windows.", 2],
  ["music", "Music", "e.g. Slow acoustic guitar with sparse upright bass. Leave empty for no music.", 2],
];
const SUBTITLES = {
  world: "Scene - the look and setting shared by every scene",
  soundscape: "Ambient - background sounds and effects",
  music: "Music - background score (empty = none)",
};
const NODE_TITLE = "#23262e";
const NODE_BODY = "#17181c";
const PORTRAIT_RE = /Portrait|Square/, LANDSCAPE_RE = /Landscape|Ultrawide|Square/;
const snap32 = (v) => Math.max(128, Math.round(v / 32) * 32);
function projected(label, mp) {
  const m = /(\d+):(\d+)/.exec(label || "");
  if (!m) return [0, 0];
  const r = Number(m[1]) / Number(m[2]), area = Math.max(0.05, Number(mp) || 0.6) * 1e6;
  const w = Math.sqrt(area * r);
  return [snap32(w), snap32(w / r)];
}
function hideWidget(w) {
  if (!w) return;
  w.hidden = true;
  w.options = { ...(w.options || {}), hidden: true };
  w.computeSize = () => [0, -4];
  for (const e of [w.element, w.inputEl]) if (e?.style) e.style.display = "none";
}

const CSS = `
.h3tl{font:12px/1.4 -apple-system,"Segoe UI",Inter,sans-serif;color:#d7d9e0;box-sizing:border-box;width:100%;height:100%;overflow-y:auto;
 background:#17181c;border-radius:10px;scrollbar-width:thin}
.h3tl *{box-sizing:border-box}
.h3tl.fit{overflow-y:hidden}
.h3tl .inner{display:flex;flex-direction:column;gap:10px;padding:10px}
.h3tl textarea,.h3tl input[type=text],.h3tl input[type=number],.h3tl select{background:#111215;color:#e8eaf0;border:1px solid #33363f;
 border-radius:7px;padding:5px 8px;font:inherit;outline:none;transition:border-color .12s,box-shadow .12s}
.h3tl textarea:focus,.h3tl input:focus,.h3tl select:focus{border-color:#5b8def;box-shadow:0 0 0 2px #5b8def33}
.h3tl textarea::placeholder,.h3tl input::placeholder{color:#5d6270}
.h3tl textarea{width:100%;resize:vertical;min-height:44px}
.h3tl input[type=text]{width:100%}
.h3tl input[type=number]{-moz-appearance:textfield}
.h3tl .sec{border:1px solid #2b2e36;border-radius:12px;padding:10px 12px 12px;background:linear-gradient(180deg,#1f2127,#1b1d22);
 display:flex;flex-direction:column;gap:8px}
.h3tl .sec>.t{font-size:11px;font-weight:700;letter-spacing:.09em;text-transform:uppercase;color:#8fb0ff;display:flex;align-items:center;gap:8px}
.h3tl .sec>.t::before{content:"";width:3px;height:12px;border-radius:2px;background:linear-gradient(180deg,#5b8def,#8b6cff)}
.h3tl .sec>.t button.power{margin-left:auto;padding:1px 12px;font-size:11px;border-radius:10px}
.h3tl .sec>.t .sub{margin-left:auto;font-weight:500;letter-spacing:0;text-transform:none;color:#6c7283}
.h3tl .row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.h3tl .row.center{justify-content:center}
.h3tl .row>.grow{flex:1;min-width:90px}
.h3tl .lab{color:#8b90a0;font-size:11px}
.h3tl button{background:#262932;color:#d7d9e0;border:1px solid #363a45;border-radius:7px;padding:4px 10px;cursor:pointer;font:inherit;
 transition:background .12s,border-color .12s,transform .05s}
.h3tl button:hover:not(:disabled){background:#2f333e;border-color:#4a5062}
.h3tl button:active:not(:disabled){transform:translateY(1px)}
.h3tl button.on{background:#25503f;border-color:#3fae83;color:#d9fff0}
.h3tl button.warn.on{background:#5a2f2a;border-color:#d98c7a;color:#ffe4de}
.h3tl button.has:not(.on){border-color:#3fae83}
.h3tl button:disabled{opacity:.35;cursor:default}
.h3tl button.primary{background:linear-gradient(135deg,#4f7df0,#7b5cf0);border-color:transparent;color:#fff;font-weight:600}
.h3tl button.primary:hover:not(:disabled){background:linear-gradient(135deg,#5f8bff,#8b6cff)}
.h3tl .seg{display:flex;gap:10px;justify-content:flex-start}
.h3tl .seg button{flex:1;display:flex;align-items:center;justify-content:center;gap:9px;padding:9px 12px;border-radius:11px;
 font-size:13px;font-weight:600;background:#20232b;border:1px solid #333744}
.h3tl .seg button.on{background:linear-gradient(135deg,#4f7df0,#7b5cf0);border-color:transparent;color:#fff;box-shadow:0 4px 14px #5b6cf055}
.h3tl .seg .ico{display:inline-block;border:2px solid currentColor;border-radius:3px;opacity:.9}
.h3tl .seg .ico.p{width:11px;height:17px}
.h3tl .seg .ico.l{width:17px;height:11px}
.h3tl .pills{display:flex;gap:8px}
.h3tl .pills button{flex:1;padding:6px 10px;border-radius:9px}
.h3tl .ratio{width:210px}
.h3tl .fl{min-width:82px}
.h3tl .wh{width:72px;text-align:center}
.h3tl .x{color:#6c7283}
.h3tl .eq{color:#fbbf6a;font-weight:700}
.h3tl .scene{border:1px solid #2f323c;border-radius:11px;padding:9px;background:#202228;display:flex;flex-direction:column;gap:7px}
.h3tl .scene.off{opacity:.5}
.h3tl .scene .h{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.h3tl .scene .h b{color:#fbbf6a;font-size:13px;margin-right:2px}
.h3tl .scene .h .grow{flex:1}
.h3tl .tick{display:inline-flex;gap:5px;align-items:center;background:#1c2b26;border:1px solid #2f5a49;border-radius:14px;padding:2px 10px;cursor:pointer}
.h3tl .tick input{margin:0;accent-color:#3fae83}
.h3tl .unused .tick{background:#25262b;border-color:#3a3d46;color:#7b7f8c;opacity:.55;filter:grayscale(1)}
.h3tl .muted{color:#8b90a0}
.h3crop-back{position:fixed;inset:0;background:#000b;z-index:10000;display:flex;align-items:center;justify-content:center}
.h3crop-dlg{background:#1b1d24;border:1px solid #3a3e4a;border-radius:10px;padding:14px;color:#d8dbe6;font:13px sans-serif;max-width:92vw;max-height:92vh;display:flex;flex-direction:column;gap:10px}
.h3crop-dlg .bar{display:flex;gap:8px;align-items:center;justify-content:flex-end}
.h3crop-dlg button{background:#2a2d38;color:#d8dbe6;border:1px solid #3a3e4a;border-radius:6px;padding:4px 12px;cursor:pointer}
.h3crop-dlg button.primary{background:#2f5fcf;border-color:#5b8def}
.h3crop-view{position:relative;align-self:center;line-height:0;user-select:none;touch-action:none;background:#111}
.h3crop-view img{display:block;pointer-events:none}
.h3crop-win{position:absolute;border:2px solid #5b8def;box-shadow:0 0 0 9999px #000a;cursor:move;box-sizing:border-box}
.h3tl .thumb{width:44px;height:44px;object-fit:cover;border-radius:7px;border:1px solid #3a3e4a;background:#111}
.h3tl .cast{display:grid;grid-template-columns:minmax(90px,1fr) 2fr auto;gap:6px;align-items:center}
.h3tl .cast .look{grid-column:1/-1}
.h3tl .cast+.cast{margin-top:4px;padding-top:8px;border-top:1px solid #2b2e36}
.h3tl .tag{font-size:10px;color:#7fe0b8;background:#17261f;border:1px solid #28483a;border-radius:6px;padding:2px 6px;white-space:nowrap;overflow:hidden;
 text-overflow:ellipsis;max-width:150px}
.h3tl .dlg{border:1px dashed #333744;border-radius:9px;padding:6px;display:flex;flex-direction:column;gap:6px}
.h3tl .sublabel{margin:2px 0 -4px 2px;color:#9aa3bd}
.h3tl .readout{color:#7fbf9f;white-space:pre-wrap;font-size:11px}
.h3tl .readout:empty{display:none}
.h3tl .warn-note{color:#fbbf6a;font-size:11px;padding:0 2px}
`;

function injectCss() {
  if (document.getElementById("h3tl-css")) return;
  const s = document.createElement("style");
  s.id = "h3tl-css";
  s.textContent = CSS;
  document.head.appendChild(s);
}

function el(tag, props = {}, kids = []) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (k === "class") e.className = v;
    else if (k === "style") e.style.cssText = v;
    else if (k.startsWith("data-")) e.setAttribute(k, String(v));
    else if (k.startsWith("on") && typeof v === "function") e.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null) e[k] = v;
  }
  for (const c of [].concat(kids)) if (c !== null && c !== undefined) e.append(c.nodeType ? c : document.createTextNode(String(c)));
  return e;
}

const norm = (n) => String(n || "").replace(/\\/g, "/").replace(/\.safetensors$/i, "").trim();
const baseName = (n) => norm(n).split("/").pop();
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

// ---------------------------------------------------------------------------------------------- detecting RefMods

function linkOf(id) {
  const g = app.graph;
  return g?.links?.get ? g.links.get(id) : g?.links?.[id];
}

/** The Load H3 RefMods node feeding `mods` (through reroutes / passthrough nodes), or null. */
function findLoader(node) {
  let link = node.inputs?.find((i) => i.name === "mods")?.link;
  const seen = new Set();
  while (link !== null && link !== undefined) {
    const l = linkOf(link);
    const n = l ? app.graph.getNodeById(l.origin_id) : null;
    if (!n || seen.has(n.id)) return null;
    seen.add(n.id);
    if (n.type === "MiniMaxH3RefModsLoader") return n;
    link = n.inputs?.find((i) => i.link != null && (i.type === "H3_REF_MODS" || i.type === "*"))?.link;
  }
  return null;
}

/** [{mod, label}] for every slot of the loader that loads something. */
function detectMods(node) {
  const loader = findLoader(node);
  if (!loader) return { found: false, mods: [] };
  if (loader.mode === 2 || loader.mode === 4) return { found: true, mods: [] };       // muted / bypassed
  const out = [];
  for (let i = 1; i <= 8; i++) {
    const m = loader.widgets?.find((w) => w.name === "mod_" + i);
    const s = loader.widgets?.find((w) => w.name === "strength_" + i);
    const v = m?.value;
    if (!v || v === "(none)" || v === "None") continue;
    if (s && Number(s.value) <= 0) continue;
    if (out.some((o) => norm(o.mod) === norm(v))) continue;
    out.push({ mod: String(v), label: baseName(v) });
  }
  return { found: true, mods: out };
}

// ---------------------------------------------------------------------------------------------- the editor

class Editor {
  constructor(node) {
    this.node = node;
    this.tw = node.widgets.find((w) => w.name === "timeline");
    this.aw = node.widgets.find((w) => w.name === "aspect_ratio");
    this.mw = node.widgets.find((w) => w.name === "megapixels");
    this.state = this.parse(this.tw?.value);
    this.detected = { found: false, mods: [] };
    this.sig = null;
    this.readout = "";
    this.root = el("div", { class: "h3tl" });
    this.inner = el("div", { class: "inner" });
    this.root.append(this.inner);
    this.autoFit = true;                 // a fresh node is fitted to its content; cleared for saved workflows and by hand-resizing
    this.natural = 560;
    this.root.addEventListener("wheel", (e) => { if (this.root.scrollHeight > this.root.clientHeight) e.stopPropagation(); }, { passive: true });
    this.root.addEventListener("keydown", (e) => e.stopPropagation());
    this.root.addEventListener("pointerdown", () => this.endAutoFit(), true);      // working with the node: size is now fixed
    this.timer = setInterval(() => this.poll(), 700);
    // Whenever the content or the box it sits in changes size (first layout, fonts loading, the frontend resetting the
    // node's size) a node that is still on automatic sizing is fitted again, so nothing is ever cut off.
    if (typeof ResizeObserver !== "undefined") {
      this.observer = new ResizeObserver(() => {
        if (this.fitting) return;
        if (!this.autoFit) return;
        if (Math.abs(this.inner.offsetHeight - this.root.clientHeight) > 1 || !this.fitDone) this.scheduleFit();
      });
      this.observer.observe(this.inner);
      this.observer.observe(this.root);
    }
    this.syncCast(true);
    this.render();
  }

  // While the node sizes itself to its content there is nothing to scroll, and a scrollbar would only narrow the
  // content and change its height (a feedback loop); the scrollbar returns once the user resizes the node by hand.
  get autoFit() { return this._auto; }
  set autoFit(v) { this._auto = v; this.root?.classList.toggle("fit", !!v); this.applyHeight?.(); }

  destroy() { clearInterval(this.timer); this.observer?.disconnect(); }

  // ---- state
  parse(raw) {
    let d = {};
    try { d = typeof raw === "string" && raw.trim() ? JSON.parse(raw) : {}; } catch { d = {}; }
    if (!d || typeof d !== "object") d = {};
    const s = {
      style: String(d.style || "live_action"),
      refmods_off: d.refmods_off === true,
      world: String(d.world || ""), soundscape: String(d.soundscape || ""), music: String(d.music || ""),
      // each global prompt is used only while its button is on (older workflows: on when they have text)
      ...Object.fromEntries(["world", "soundscape", "music"].map((k) => [k + "_on", d[k + "_on"] === undefined ? !!String(d[k] || "").trim() : d[k + "_on"] === true])),
      cast: (Array.isArray(d.cast) ? d.cast : []).map((c) => ({ name: String(c?.name ?? ""), outfit: String(c?.outfit ?? ""), appearance: String(c?.appearance ?? ""), mod: String(c?.mod ?? "") })),
      scenes: (Array.isArray(d.scenes) ? d.scenes : []).slice(0, MAX_SCENES).map((sc) => ({
        ...DEFAULT_SCENE(), ...sc,
        cast: Array.isArray(sc?.cast) ? sc.cast.map(Number).filter(Number.isFinite) : [],
        mods: Array.isArray(sc?.mods) ? sc.mods.map(String) : null,       // who is ticked, by RefMod name (survives reloads)
        dialogue: Array.isArray(sc?.dialogue) ? sc.dialogue.map((x) => (typeof x === "string" ? { cast: 0, text: x, lang: "English" } : { cast: Number(x?.cast) || 0, mod: String(x?.mod ?? ""), text: String(x?.text ?? ""), lang: String(x?.lang || "English") })) : [],
      })),
      custom_w: Number(d.custom_w) || 0, custom_h: Number(d.custom_h) || 0,
      window: Number(d.window) || 0, preroll: Number(d.preroll) || 0, picmod: d.picmod === undefined ? 0.5 : Number(d.picmod),
      keep_blend: d.keep_blend === undefined ? 1 : Number(d.keep_blend), orient: d.orient || "portrait",
      stash: d.stash && typeof d.stash === "object" ? d.stash : {},
    };
    if (!s.scenes.length) s.scenes.push(DEFAULT_SCENE());
    return s;
  }

  save() {
    if (!this.tw) return;
    const v = JSON.stringify(this.state);
    if (this.tw.value !== v) {
      this.tw.value = v;
      this.tw.callback?.(v);
      this.node.graph?.setDirtyCanvas?.(true, true);
    }
  }

  reload() {                         // after the workflow restored the widget values
    this.tw = this.node.widgets.find((w) => w.name === "timeline");
    this.aw = this.node.widgets.find((w) => w.name === "aspect_ratio");
    this.mw = this.node.widgets.find((w) => w.name === "megapixels");
    this.state = this.parse(this.tw?.value);
    if (/Landscape|Ultrawide/.test(this.aw?.value || "")) this.state.orient = "landscape";
    else if (/Portrait/.test(this.aw?.value || "")) this.state.orient = "portrait";
    this.sig = null;
    this.syncCast(true);
    this.render();
  }

  // ---- RefMods -> characters
  poll() {
    if (!this.node.graph || app.configuringGraph) return;
    const d = detectMods(this.node);
    const sig = JSON.stringify([d.found, d.mods.map((m) => norm(m.mod))]);
    if (sig === this.sig) return;
    this.sig = sig;
    this.detected = d;
    this.syncCast(false);
    this.render();
  }

  /** Make state.cast match the loaded RefMods, keeping names and every scene's ticks. */
  syncCast(initial) {
    const d = initial ? detectMods(this.node) : this.detected;
    this.detected = d;
    this.sig = JSON.stringify([d.found, d.mods.map((m) => norm(m.mod))]);
    if (!d.found) return;                                  // cannot see the loader: leave the characters alone
    const st = this.state, old = st.cast, used = new Set();
    if (!d.mods.length && st.scenes.some((sc) => !sc.mods)) return;      // an older workflow still loading: change nothing yet
    const next = [], map = {};                              // map: old 1-based index -> new 1-based index
    d.mods.forEach((m, k) => {
      let oi = old.findIndex((o, i) => !used.has(i) && o.mod && norm(o.mod) === norm(m.mod));
      if (oi < 0 && old[k] && !old[k].mod && !used.has(k)) oi = k;                   // workflows from the earlier node
      let entry;
      if (oi >= 0) { used.add(oi); entry = { ...old[oi], mod: m.mod }; map[oi + 1] = next.length + 1; }
      else {
        const s = st.stash[norm(m.mod)];
        entry = { name: s?.name ?? m.label, outfit: s?.outfit ?? "", appearance: s?.appearance ?? "", mod: m.mod };
      }
      next.push(entry);
    });
    old.forEach((o, i) => { if (!used.has(i) && o.mod) st.stash[norm(o.mod)] = { name: o.name, outfit: o.outfit, appearance: o.appearance }; });
    // Scenes remember who is ticked BY RefMod NAME (sc.mods), so a RefMod that is briefly not seen (a workflow
    // loading, a slot switched to (none) and back) keeps its ticks; sc.cast (the indexes Python reads) is derived.
    const keyOf = (n) => norm(next[n - 1]?.mod);
    for (const sc of st.scenes) {
      if (!sc.mods) sc.mods = [...new Set(sc.cast.map((c) => map[c]).filter(Boolean).map(keyOf))];
      for (const dl of sc.dialogue) if (!dl.mod && dl.cast) dl.mod = keyOf(map[dl.cast]) || "";
    }
    st.cast = next;
    for (const sc of st.scenes) {
      sc.cast = next.map((c, i) => (sc.mods.includes(norm(c.mod)) ? i + 1 : 0)).filter(Boolean);
      for (const dl of sc.dialogue) dl.cast = dl.mod ? next.findIndex((c) => norm(c.mod) === dl.mod) + 1 : 0;
    }
    this.save();
  }

  castName(i) {
    const c = this.state.cast[i - 1];
    return (c && (c.name || baseName(c.mod))) || "character " + i;
  }

  /** Characters: RefMods given the same name are ONE character (several files of one person stacked, or a body-shape
   * RefMod named after them), as in nodes.py. -> [{first, idxs}] with 1-based cast indexes, in cast order. */
  characters() {
    const out = [], at = {};
    this.state.cast.forEach((c, ci) => {
      const key = (c.name || baseName(c.mod)).trim().toLowerCase() || "#" + ci;
      if (!(key in at)) { at[key] = out.length; out.push({ first: ci + 1, idxs: [] }); }
      out[at[key]].idxs.push(ci + 1);
    });
    return out;
  }

  charOf(idx) { return this.characters().find((g) => g.idxs.includes(idx)) || null; }

  charLabel(g) { return g ? this.castName(g.first) + (g.idxs.length > 1 ? " (" + g.idxs.length + " RefMods)" : "") : ""; }

  /** Tick or untick a whole character (every RefMod file of it) in a scene. */
  setTicked(sc, g, on) {
    const keys = g.idxs.map((x) => norm(this.state.cast[x - 1]?.mod));
    sc.cast = on ? [...new Set([...sc.cast, ...g.idxs])].sort((a, b) => a - b) : sc.cast.filter((x) => !g.idxs.includes(x));
    sc.mods = (sc.mods || []).filter((m) => !keys.includes(m)).concat(on ? keys : []);
  }

  refreshNames() {                  // the tick labels follow the name as it is typed
    this.root.querySelectorAll("[data-cast-name]").forEach((n) => { n.textContent = this.charLabel(this.charOf(Number(n.dataset.castName))); });
    this.root.querySelectorAll("option[data-cast-opt]").forEach((o) => { o.textContent = this.charLabel(this.charOf(Number(o.dataset.castOpt))); });
  }

  // ---- pictures
  async upload(file) {
    const fd = new FormData();
    fd.append("image", file);
    fd.append("type", "input");
    const r = await api.fetchApi("/upload/image", { method: "POST", body: fd });
    if (r.status !== 200) throw new Error(r.statusText);
    const j = await r.json();
    return (j.subfolder ? j.subfolder + "/" : "") + j.name;
  }

  thumbUrl(name) {
    const parts = String(name).split("/");
    const file = parts.pop();
    return api.apiURL(`/view?filename=${encodeURIComponent(file)}&type=input&subfolder=${encodeURIComponent(parts.join("/"))}`);
  }

  // ---- rendering
  section(title, kids, sub = "") {
    const right = sub && sub.nodeType ? sub : sub ? el("span", { class: "sub" }, [sub]) : null;
    return el("div", { class: "sec" }, [el("div", { class: "t" }, [title, right]), ...[].concat(kids)]);
  }

  render() {
    const st = this.state, root = this.root, inner = this.inner;
    const keepScroll = root.scrollTop;
    inner.replaceChildren();
    const bind = (obj, key, node) => { node.addEventListener("input", () => { obj[key] = node.value; this.save(); }); return node; };

    inner.append(this.formatSection(), this.promptSection(bind));

    // RefMods
    const castKids = [];
    const off = st.refmods_off;
    if (off) castKids.push(el("div", { class: "muted" }, ["RefMods are switched off. Scenes are made without them (plain text to video, or from their pictures)."]));
    else if (!this.detected.found) castKids.push(el("div", { class: "muted" }, ["Connect a Load H3 RefMods node to `mods` to list its RefMods here. Without RefMods the node works as plain text to video."]));
    else if (!st.cast.length) castKids.push(el("div", { class: "muted" }, ["No RefMod is loaded (all slots are (none) or strength 0)."]));
    if (!off) st.cast.forEach((c) => {
      const name = el("input", { type: "text", value: c.name, placeholder: baseName(c.mod) || "name" });
      name.title = "Give RefMods of the same person the same name to stack them into one character";
      name.addEventListener("input", () => { c.name = name.value; this.save(); this.refreshNames(); });
      name.addEventListener("change", () => this.render());          // the same name now = one character: regroup
      const outfit = el("input", { type: "text", value: c.outfit, placeholder: "outfit (optional, kept in every scene)" });
      outfit.addEventListener("input", () => { c.outfit = outfit.value; this.save(); });
      const look = el("input", { type: "text", class: "look", value: c.appearance,
        placeholder: "appearance (optional): hair, eyes, face, tattoos - tells similar people apart" });
      look.addEventListener("input", () => { c.appearance = look.value; this.save(); });
      castKids.push(el("div", { class: "cast", title: c.mod }, [name, outfit, el("span", { class: "tag" }, [baseName(c.mod)]), look]));
    });
    if (!off && st.cast.length > 1) castKids.push(el("div", { class: "muted" }, [
      "Stacking: give several RefMods of the same person the same name and they become one character. Fill outfit and appearance on one of them."]));
    const power = el("button", { class: "power" + (off ? "" : " on"), textContent: off ? "Off" : "On",
      title: "Master switch: turn every RefMod off to use the node without them", onclick: () => { st.refmods_off = !st.refmods_off; this.save(); this.render(); } });
    inner.append(this.section("RefMods", castKids, power));

    // Timeline
    const tl = [];
    st.scenes.forEach((sc, i) => tl.push(this.sceneCard(sc, i)));
    tl.push(el("div", { class: "row" }, [
      el("button", { class: "primary", textContent: "+ Add scene", disabled: st.scenes.length >= MAX_SCENES, onclick: () => {
        const prev = st.scenes[st.scenes.length - 1];
        st.scenes.push({ ...DEFAULT_SCENE(), cast: prev ? [...prev.cast] : [], mods: prev?.mods ? [...prev.mods] : [] });
        this.save(); this.render();
      } }),
      el("span", { class: "grow" }),
      el("span", { class: "lab" }, ["window"]),
      this.select([["0", "auto"], ["5", "5 s"], ["8", "8 s"], ["10", "10 s"], ["12", "12 s"]], String(st.window), (v) => { st.window = Number(v); this.save(); }),
      el("span", { class: "lab", title: "Frames a clean-cut scene starts early, so it is already moving at the cut" }, ["pre-roll"]),
      this.select([["0", "0"], ["1", "1"], ["2", "2"]], String(st.preroll), (v) => { st.preroll = Number(v); this.save(); }),
      el("span", { class: "lab", title: "In a scene with a picture, RefMod strength is multiplied by this so the picture leads and the RefMod only helps the face. 1 = full RefMod strength." }, ["RefMod with picture"]),
      this.select([["1", "1.0"], ["0.8", "0.8"], ["0.6", "0.6"], ["0.5", "0.5"], ["0.4", "0.4"], ["0.3", "0.3"], ["0.2", "0.2"]], String(st.picmod ?? 0.5), (v) => { st.picmod = Number(v); this.save(); }),
      el("span", { class: "lab", title: "Keep: how much of a kept scene is redone where it meets a scene that is made new, so the join blends. Off = hard join." }, ["keep blend"]),
      this.select([["0", "off"], ["1", "0.7 s"], ["2", "1.4 s"], ["3", "2.1 s"]], String(st.keep_blend ?? 1), (v) => { st.keep_blend = Number(v); this.save(); }),
    ]));
    inner.append(this.section("Timeline", tl, st.scenes.length + (st.scenes.length === 1 ? " scene" : " scenes")));
    inner.append(el("div", { class: "readout" }, [this.readout]));
    root.scrollTop = keepScroll;
    this.scheduleFit();
  }

  // ---- sizing: a fresh node is made exactly as tall as its content (no empty space at the bottom)
  scheduleFit() {
    if (!this.autoFit || this.fitQueued) return;
    this.fitQueued = true;
    this.fitPhase = 0;
    let tries = 0;
    const step = () => {
      if (!this.autoFit) { this.fitQueued = false; return; }
      if (this.fit() || ++tries > 60) {
        this.fitQueued = false;
        // layout (fonts, the frontend's own sizing) can still shift just after: check again shortly
        for (const ms of [400, 1500]) setTimeout(() => {
          if (this.autoFit && Math.abs(this.inner.offsetHeight - this.root.clientHeight) > 1) this.scheduleFit();
        }, ms);
        setTimeout(() => this.endAutoFit(), 2200);   // sized: keep it
        return;
      }
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  /** End automatic sizing: settle the node at exactly the height of its content, from here on its size is its own. */
  endAutoFit() {
    if (!this.autoFit) return;
    const w = this.widget, node = this.node;
    if (w && this.root.isConnected && this.inner.offsetHeight) {
      this.fitting = true;
      try { node.setSize([node.size[0], Math.round((w.y || 0) + this.inner.offsetHeight + 16)]); } finally { this.fitting = false; }
    }
    this.autoFit = false;
    node.graph?.setDirtyCanvas?.(true, true);
  }

  /** Once the node has a size of its own, make the editor exactly as tall as the room the node gives it. */
  applyHeight() {
    const w = this.widget;
    if (!w) return;
    const h = this.autoFit ? "" : Math.max(120, Math.round(this.node.size[1] - (w.y || 0) - 16)) + "px";
    if (this.root.style.height !== h) this.root.style.height = h;
  }

  fit() {
    const node = this.node;
    if (!this.root.isConnected || !this.inner.offsetHeight) return false;
    if (!this.fitPhase) this.natural = this.inner.offsetHeight + 16;     // 1st guess; the frontend takes some margin off
    const resize = (h) => {
      this.fitting = true;
      try { node.setSize([node.size[0], h]); } finally { this.fitting = false; }
      node.graph?.setDirtyCanvas?.(true, true);
    };
    if (!this.fitPhase) {                     // 1st pass: what LiteGraph thinks the content needs
      this.fitPhase = 1;
      const h = node.computeSize([node.size[0], 0])[1];
      if (Math.abs(h - node.size[1]) > 1) resize(h);
      return false;
    }
    // later passes: close whatever gap is left between the content and the space the frontend really gave it
    const gap = this.inner.offsetHeight - this.root.clientHeight;
    if (Math.abs(gap) <= 1) { this.fitPhase = 0; this.fitDone = true; return true; }
    this.natural += gap;                       // the widget's height drives the DOM box, so correct that and re-fit
    resize(node.computeSize([node.size[0], 0])[1]);
    return false;
  }

  /** Video Settings: Portrait / Landscape, ratio list (+ Custom), megapixels, editable width x height, video style. */
  formatSection() {
    const st = this.state, aw = this.aw, mw = this.mw;
    const all = aw?.options?.values ? [...aw.options.values].filter((v) => v !== "Custom") : [];
    const listFor = (o) => all.filter((v) => (o === "portrait" ? PORTRAIT_RE : LANDSCAPE_RE).test(v));
    const isCustom = aw?.value === "Custom";
    const isPortrait = st.orient !== "landscape";
    const list = listFor(isPortrait ? "portrait" : "landscape");
    if (aw && !isCustom && list.length && !list.includes(aw.value)) this.setWidget(aw, list[0]);
    const cur = () => (aw?.value === "Custom" ? [st.custom_w || 576, st.custom_h || 1024] : projected(aw?.value, mw?.value));
    const [W, H] = cur();

    const setCustom = (w, h) => {
      st.custom_w = snap32(w); st.custom_h = snap32(h);
      st.orient = st.custom_w > st.custom_h ? "landscape" : "portrait";
      this.setWidget(aw, "Custom");
      this.save(); this.render();
    };
    const orient = (o) => () => {
      if (aw?.value === "Custom") {
        const [w, h] = cur();
        if ((o === "portrait") === (w > h)) setCustom(h, w); else { st.orient = o; this.save(); this.render(); }
        return;
      }
      st.orient = o; this.save();
      const l = listFor(o);
      if (aw && l.length && !l.includes(aw.value)) this.setWidget(aw, l.find((v) => /^(9:16|16:9)/.test(v)) || l[0]);
      this.render();
    };
    const opts = list.map((v) => [v, v]).concat([["Custom", "Custom"]]);
    const ratio = this.select(opts, aw?.value ?? "", (v) => {
      if (v === "Custom") { const [w, h] = cur(); setCustom(w, h); return; }
      this.setWidget(aw, v); this.render();
    });
    ratio.classList.add("ratio");

    const mp = el("input", { type: "number", min: 0.05, max: 16, step: 0.05, style: "width:70px", title: "Megapixels",
      value: aw?.value === "Custom" ? ((W * H) / 1e6).toFixed(2) : (mw?.value ?? 0.6) });
    mp.addEventListener("change", () => {
      const v = Number(mp.value);
      if (!(v > 0)) return;
      if (aw?.value === "Custom") { const r = W / H, w = Math.sqrt(v * 1e6 * r); setCustom(w, w / r); }
      else { this.setWidget(mw, v); this.render(); }
    });
    const wIn = el("input", { type: "number", min: 128, max: 4096, step: 32, class: "wh", value: W, title: "Width" });
    const hIn = el("input", { type: "number", min: 128, max: 4096, step: 32, class: "wh", value: H, title: "Height" });
    const commit = () => {
      const w = Number(wIn.value), h = Number(hIn.value);
      if (w > 0 && h > 0 && (snap32(w) !== W || snap32(h) !== H)) setCustom(w, h);
      else { wIn.value = W; hIn.value = H; }
    };
    wIn.addEventListener("change", commit);
    hIn.addEventListener("change", commit);

    return this.section("Video Settings", [
      el("div", { class: "seg" }, [
        el("button", { class: isPortrait ? "on" : "", onclick: orient("portrait") }, [el("span", { class: "ico p" }), "Portrait"]),
        el("button", { class: isPortrait ? "" : "on", onclick: orient("landscape") }, [el("span", { class: "ico l" }), "Landscape"]),
      ]),
      el("div", { class: "row" }, [el("span", { class: "lab fl" }, ["Ratio:"]), ratio, wIn, el("span", { class: "x" }, ["x"]), hIn]),
      el("div", { class: "row" }, [el("span", { class: "lab fl" }, ["Megapixels:"]), mp]),
      el("div", { class: "row" }, [el("span", { class: "lab fl" }, ["Video style:"]),
        this.select(STYLES, st.style, (v) => { st.style = v; this.save(); })]),
    ]);
  }

  setWidget(w, v) {
    if (!w) return;
    w.value = v;
    w.callback?.(v);
    this.node.graph?.setDirtyCanvas?.(true, true);
  }

  /** Global Prompts & Sound: Scene / Ambient / Music buttons, each opens its own text field (closed by default). */
  promptSection(bind) {
    const st = this.state;
    const bar = el("div", { class: "pills" });
    for (const [key, label] of PROMPT_FIELDS) {
      bar.append(el("button", { class: st[key + "_on"] ? "on" : "", title: st[key + "_on"] ? "on: used in every scene" : "off: not used",
        textContent: label, onclick: () => { st[key + "_on"] = !st[key + "_on"]; this.save(); this.render(); } }));
    }
    const kids = [bar];
    for (const [key, , hint, rows] of PROMPT_FIELDS) {
      if (st[key + "_on"]) kids.push(el("div", { class: "lab sublabel" }, [SUBTITLES[key]]), bind(st, key, el("textarea", { rows, value: st[key], placeholder: hint })));
    }
    return this.section("Global Prompts & Sound", kids);
  }

  /** Crop editor: drag the box over the picture to choose which part the video frame shows. The box has the aspect
   *  ratio of the selected video size; sc.x / sc.y (0..1) are where it sits in the room the picture leaves it. */
  cropDialog(sc) {
    const aw = this.aw, mw = this.mw, st = this.state;
    const [W, H] = aw?.value === "Custom" ? [st.custom_w || 576, st.custom_h || 1024] : projected(aw?.value, mw?.value);
    const frameAspect = W / H;
    const back = el("div", { class: "h3crop-back" });
    const close = () => { back.remove(); document.removeEventListener("keydown", onKey, true); this.save(); this.render(); };
    const onKey = (e) => { if (e.key === "Escape") { e.stopPropagation(); close(); } };
    document.addEventListener("keydown", onKey, true);
    back.addEventListener("pointerdown", (e) => { if (e.target === back) close(); });

    const view = el("div", { class: "h3crop-view" });
    const img = el("img", { src: this.thumbUrl(sc.picture) });
    const win = el("div", { class: "h3crop-win" });
    view.append(img, win);
    const note = el("div", { class: "muted", style: "max-width:520px" });
    let dims = null;
    const layout = () => {
      const nw = img.naturalWidth, nh = img.naturalHeight;
      if (!nw || !nh) return;
      const k = Math.min((window.innerWidth * 0.8) / nw, (window.innerHeight * 0.7) / nh);
      const dw = Math.round(nw * k), dh = Math.round(nh * k);
      img.style.width = dw + "px"; img.style.height = dh + "px";
      let ww = dw, wh = dw / frameAspect;
      if (wh > dh) { wh = dh; ww = dh * frameAspect; }
      win.style.width = ww + "px"; win.style.height = wh + "px";
      dims = { dw, dh, ww, wh };
      place();
    };
    const place = () => {
      if (!dims) return;
      win.style.left = (dims.dw - dims.ww) * (sc.x ?? 0.5) + "px"; win.style.top = (dims.dh - dims.wh) * (sc.y ?? 0.5) + "px";
    };
    const refreshNote = () => {
      note.textContent = `Video frame ${W}x${H}. ` + ((sc.fit || "cut") === "cut"
        ? "Drag the box: only what is inside it is used."
        : "The picture is set to 'fit (bars)', so it is not cropped. Switch it to 'fill (crop)' for the crop to apply.");
      win.style.opacity = (sc.fit || "cut") === "cut" ? "1" : "0.4";
    };
    img.addEventListener("load", layout);
    win.addEventListener("pointerdown", (e) => {
      if (!dims) return;
      e.preventDefault(); win.setPointerCapture(e.pointerId);
      const sx = e.clientX, sy = e.clientY, x0 = sc.x ?? 0.5, y0 = sc.y ?? 0.5;
      const move = (m) => {
        const roomX = dims.dw - dims.ww, roomY = dims.dh - dims.wh;
        if (roomX > 0.5) sc.x = clamp(x0 + (m.clientX - sx) / roomX, 0, 1);
        if (roomY > 0.5) sc.y = clamp(y0 + (m.clientY - sy) / roomY, 0, 1);
        place();
      };
      const up = () => { win.removeEventListener("pointermove", move); win.removeEventListener("pointerup", up); this.save(); };
      win.addEventListener("pointermove", move); win.addEventListener("pointerup", up);
    });
    const fitSel = this.select([["cut", "fill (crop)"], ["fit", "fit (bars)"]], sc.fit || "cut", (v) => { sc.fit = v; this.save(); refreshNote(); });
    const dlg = el("div", { class: "h3crop-dlg" }, [
      el("div", {}, ["Crop - scene picture"]), view, note,
      el("div", { class: "bar" }, [fitSel,
        el("button", { textContent: "Center", onclick: () => { sc.x = 0.5; sc.y = 0.5; place(); this.save(); } }),
        el("button", { class: "primary", textContent: "Done", onclick: close })]),
    ]);
    back.append(dlg);
    document.body.append(back);
    refreshNote();
    if (img.complete) layout();
  }

  select(options, value, onchange) {
    const s = el("select", {}, options.map(([v, t]) => el("option", { value: v, textContent: t })));
    if (!options.some(([v]) => v === value)) s.append(el("option", { value, textContent: value }));
    s.value = value;
    s.addEventListener("change", () => onchange(s.value));
    return s;
  }

  toggle(label, title, on, onclick, extra = "") {
    return el("button", { class: (on ? "on " : "") + extra, textContent: label, title, onclick });
  }

  sceneCard(sc, i) {
    const st = this.state;
    const firstActive = st.scenes.findIndex((s) => !s.off) === i;
    const card = el("div", { class: "scene" + (sc.off ? " off" : "") });

    const len = el("input", { type: "number", min: 4, max: 120, step: 0.5, value: sc.length, style: "width:62px" });
    len.addEventListener("input", () => { sc.length = clamp(Number(len.value) || 5, 4, 120); this.save(); });
    const mv = (d) => { const j = i + d; if (j < 0 || j >= st.scenes.length) return; [st.scenes[i], st.scenes[j]] = [st.scenes[j], st.scenes[i]]; this.save(); this.render(); };
    const cutBtn = this.toggle("✂ cut", "Start this scene with a clean cut (a new shot) instead of blending from the previous one", sc.cut && !firstActive, () => { sc.cut = !sc.cut; this.save(); this.render(); });
    cutBtn.disabled = firstActive;
    card.append(el("div", { class: "h" }, [
      el("b", {}, ["Scene " + (i + 1)]), len, el("span", { class: "muted" }, ["s"]),
      cutBtn,
      this.toggle("🔒 keep", "Hold this scene as your last Run made it; change the seed to redo only the other scenes", sc.keep, () => { sc.keep = !sc.keep; this.save(); this.render(); }),
      this.toggle("off", "Leave this scene out of the video", sc.off, () => { sc.off = !sc.off; this.save(); this.render(); }, "warn"),
      el("span", { class: "grow" }), el("button", { textContent: "↑", disabled: i === 0, onclick: () => mv(-1) }),
      el("button", { textContent: "↓", disabled: i === st.scenes.length - 1, onclick: () => mv(1) }),
      el("button", { textContent: "✕", disabled: st.scenes.length === 1, title: "Delete scene", onclick: () => { st.scenes.splice(i, 1); this.save(); this.render(); } }),
    ]));

    const words = el("textarea", { rows: 3, value: sc.words, placeholder: "What happens in this scene. Use a character's name. Write camera moves if you want them (e.g. \"The camera pushes in slowly\")." });
    words.addEventListener("input", () => { sc.words = words.value; this.save(); });
    card.append(words);

    // who is in the scene: one tickbox per character, labelled with the character's current name
    if (st.cast.length && !st.refmods_off) {
      // image to video (this scene's picture, or the one it carries on from): the RefMods are not used, so show them dimmed
      const picSrc = sc.picture ? i : this.inheritedPicture(i);      // inheritedPicture() is null for a scene's own picture
      const unused = picSrc !== null && st.scenes[picSrc].picmode === "i2v";
      const row = el("div", { class: "row" + (unused ? " unused" : ""), title: unused ? "Not used: this scene is image to video" : "" },
        [el("span", { class: "muted" }, [unused ? "In this scene (not used - image to video):" : "In this scene:"])]);
      this.characters().forEach((g) => {
        const cb = el("input", { type: "checkbox", checked: g.idxs.some((x) => sc.cast.includes(x)) });
        cb.addEventListener("change", () => {
          this.setTicked(sc, g, cb.checked);
          this.save();
          if (sc.dialogue.some((d) => g.idxs.includes(d.cast))) this.render();      // show or clear the dialogue warning
        });
        const files = g.idxs.map((x) => baseName(st.cast[x - 1].mod)).join(", ");
        row.append(el("label", { class: "tick", title: files }, [cb, el("span", { "data-cast-name": g.first, textContent: this.charLabel(g) })]));
      });
      card.append(row);
    }

    // picture
    const pic = el("div", { class: "row" });
    if (sc.picture) pic.append(el("img", { class: "thumb", src: this.thumbUrl(sc.picture), title: sc.picture }));
    const file = el("input", { type: "file", accept: "image/*", style: "display:none" });
    file.addEventListener("change", async () => {
      if (!file.files?.[0]) return;
      try { sc.picture = await this.upload(file.files[0]); this.save(); this.render(); }
      catch (e) { this.readout = "Upload failed: " + e.message; this.render(); }
    });
    pic.append(el("span", { class: "muted" }, ["Picture:"]), el("button", { textContent: sc.picture ? "Replace…" : "Upload…", onclick: () => file.click() }),
      el("button", { textContent: "Crop", disabled: !sc.picture, title: sc.picture ? "Choose which part of the picture is used" : "Add a picture first",
        style: sc.picture ? "" : "opacity:.4;cursor:not-allowed", onclick: () => this.cropDialog(sc) }), file);
    if (sc.picture) {
      const modeSel = this.select([["swap", "scene basis - replace character"], ["head", "scene basis - replace head only"],
        ["i2v", "image to video - RefMods not used"]],
        sc.picmode || "swap", (v) => { sc.picmode = v; this.save(); this.render(); });
      modeSel.title = "replace character: the picture sets the scene and the ticked RefMods take over its subject.\nreplace head only: only the head is swapped, body, clothing, pose and setting stay as in the picture.\nimage to video: the picture is animated as it is and the scene's RefMods are ignored.";
      pic.append(modeSel,
        el("button", { textContent: "✕", title: "No picture", onclick: () => { sc.picture = null; this.save(); this.render(); } }));
    } else {
      const from = this.inheritedPicture(i);
      pic.append(el("span", { class: "muted" }, [from === null ? "optional - none = text only"
        : `none - uses scene ${from + 1}'s picture as the look (a cut starts fresh)`]));
    }
    card.append(pic);

    // dialogue
    const dl = el("div", { class: "sec", style: "padding:4px" });
    sc.dialogue.forEach((d, di) => {
      const who = el("select", {}, [el("option", { value: "0", textContent: "(anyone)" }),
        ...this.characters().map((g) => el("option", { value: String(g.first), textContent: this.charLabel(g), "data-cast-opt": g.first }))]);
      who.value = String(d.cast ? (this.charOf(d.cast)?.first ?? d.cast) : 0);
      who.addEventListener("change", () => {
        d.cast = Number(who.value); d.mod = d.cast ? norm(st.cast[d.cast - 1]?.mod) : "";
        const g = d.cast ? this.charOf(d.cast) : null;
        if (g && !st.refmods_off && !g.idxs.some((x) => sc.cast.includes(x))) this.setTicked(sc, g, true);   // a speaker is in the scene
        this.save(); this.render();
      });
      const text = el("input", { type: "text", value: d.text, placeholder: "spoken line (kept word for word)" });
      text.addEventListener("input", () => { d.text = text.value; this.save(); });
      const lang = el("input", { type: "text", value: d.lang, style: "width:70px", title: "language tag" });
      lang.addEventListener("input", () => { d.lang = lang.value || "English"; this.save(); });
      dl.append(el("div", { class: "row" }, [who, el("span", { class: "grow" }, [text]), lang,
        el("button", { textContent: "✕", onclick: () => { sc.dialogue.splice(di, 1); this.save(); this.render(); } })]));
      const sg = d.cast && !st.refmods_off ? this.charOf(d.cast) : null;
      if (sg && !sg.idxs.some((x) => sc.cast.includes(x))) {
        dl.append(el("div", { class: "warn-note" }, [this.castName(sg.first) + " is not ticked in this scene, so this line goes to an unnamed speaker."]));
      }
    });
    dl.append(el("div", {}, [el("button", { textContent: "+ dialogue line", onclick: () => { sc.dialogue.push({ cast: 0, text: "", lang: "English" }); this.save(); this.render(); } })]));
    card.append(dl);
    return card;
  }

  /** The scene whose picture scene i uses when it has none of its own (pictures carry forward until a clean cut,
   * as in nodes.py), or null. Switched-off scenes are skipped. */
  inheritedPicture(i) {
    let src = null, first = true;
    for (let j = 0; j <= i; j++) {
      const s = this.state.scenes[j];
      if (s.off) continue;
      if (!first && s.cut) src = null;
      first = false;
      if (s.picture) src = j;
    }
    return src === i ? null : src;
  }

  setReadout(text) { this.readout = text; const r = this.root.querySelector(".readout"); if (r) r.textContent = text; }
}

// ---------------------------------------------------------------------------------------------- extension

app.registerExtension({
  name: "H3.RefModTimeline",

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE) return;
    injectCss();
    const styles = nodeData?.input?.required?.timeline?.[1]?.h3_styles;
    if (Array.isArray(styles) && styles.length) STYLES = styles.map(([k, label]) => [String(k), String(label)]);

    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      created?.apply(this, arguments);
      // the JSON text, and the ratio / megapixel values the Format section drives, are not for people to edit
      for (const n of ["timeline", "aspect_ratio", "megapixels"]) hideWidget(this.widgets?.find((w) => w.name === n));
      // the node's own chrome (title bar, slot area, body) in the editor's palette
      this.color = NODE_TITLE;
      this.bgcolor = NODE_BODY;
      const ed = new Editor(this);
      this._h3tl = ed;
      const w = this.addDOMWidget("h3_refmod_timeline_ui", "h3tl", ed.root, {
        serialize: false, hideOnZoom: false,
        getMinHeight: () => (ed.autoFit ? ed.natural : 120), getHeight: () => (ed.autoFit ? ed.natural : 120),
      });
      // Sizing. A fresh node is made as tall as its content once. After that the node keeps the size it has and the
      // editor fills it (applyHeight), scrolling content that does not fit (a new scene, say) instead of stretching
      // the node. The minimum height reported to LiteGraph stays small and constant so it never fights the size.
      ed.widget = w;
      w.computeSize = (width) => [width, ed.autoFit ? ed.natural : 120];
      this.setSize([640, this.size?.[1] || 600]);
      ed.render();                       // measures the content and fits the node to it
    };

    const added = nodeType.prototype.onAdded;
    nodeType.prototype.onAdded = function () {
      const r = added?.apply(this, arguments);
      const ed = this._h3tl;
      if (ed && ed.autoFit) {                  // a new node: LiteGraph has just reset its size, so fit it again
        ed.fitDone = false;
        this.setSize([640, this.size?.[1] || 600]);
        ed.scheduleFit();
      }
      return r;
    };

    const configure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = configure?.apply(this, arguments);
      if (this._h3tl) this._h3tl.autoFit = false;      // a saved workflow keeps its saved size
      this._h3tl?.reload();
      return r;
    };

    const connections = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function () {
      const r = connections?.apply(this, arguments);
      setTimeout(() => this._h3tl?.poll(), 0);
      return r;
    };

    const executed = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      executed?.apply(this, arguments);
      const e = message?.h3_refmod_timeline?.[0];
      if (!e) return;
      const spans = (e.scenes || []).map((s, i) => `scene ${i + 1}: ${s[0]}-${s[1]} s`).join("   ");
      this._h3tl?.setReadout(`${e.width}x${e.height}, ${e.seconds} s   ${spans}${e.keep ? "\n" + e.keep : ""}\n${(e.info || []).join("   ")}`);
    };

    // a thin accent line where the title bar meets the body, like the section titles
    const drawFg = nodeType.prototype.onDrawForeground;
    nodeType.prototype.onDrawForeground = function (ctx) {
      drawFg?.apply(this, arguments);
      this._h3tl?.applyHeight();
      if (this.flags?.collapsed) return;
      const g = ctx.createLinearGradient(0, 0, this.size[0], 0);
      g.addColorStop(0, "#5b8def");
      g.addColorStop(1, "#8b6cff");
      ctx.save();
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, this.size[0], 2);
      ctx.restore();
    };

    const resized = nodeType.prototype.onResize;
    nodeType.prototype.onResize = function () {
      const r = resized?.apply(this, arguments);
      if (this._h3tl && !this._h3tl.fitting && app.canvas?.resizing_node === this) this._h3tl.autoFit = false;      // the user took over the size
      return r;
    };

    const removed = nodeType.prototype.onRemoved;
    nodeType.prototype.onRemoved = function () {
      this._h3tl?.destroy();
      return removed?.apply(this, arguments);
    };
  },
});
