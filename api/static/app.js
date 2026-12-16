/* Misinformation Checker dashboard: talks to the FastAPI backend (api/main.py).
   All text from the server is inserted with textContent (never innerHTML): evidence passages come from the web. */
"use strict";

// ------------------------------------------------------------------ helpers
const $ = (sel, root = document) => root.querySelector(sel);

function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  setAttrs(el, attrs);
  append(el, children);
  return el;
}
const SVG_NS = "http://www.w3.org/2000/svg";
function s(tag, attrs, ...children) {
  const el = document.createElementNS(SVG_NS, tag);
  setAttrs(el, attrs);
  append(el, children);
  return el;
}
function setAttrs(el, attrs) {
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.setAttribute("class", v);
    else if (k === "text") el.textContent = v;
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
}
function append(el, children) {
  for (const c of children.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
}
const fmt = (x, d = 2) => (x === null || x === undefined || Number.isNaN(x)) ? "–" : Number(x).toFixed(d);
const signed = (x, d = 2) => { const r = Number(x.toFixed(d)); return (r > 0 ? "+" : r < 0 ? "−" : "") + Math.abs(r).toFixed(d); };
const pct = (x) => `${Math.round(x * 100)}%`;
const clamp01 = (x) => Math.min(Math.max(x, 0), 1);
const safeUrl = (u) => (typeof u === "string" && /^https?:\/\//i.test(u)) ? u : null;
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

const ICONS = {
  check: "M6 12.5l4 4 8-9",
  cross: "M7 7l10 10M17 7L7 17",
  question: "M9.2 9.2a2.9 2.9 0 1 1 4 2.7c-.8.4-1.2 1-1.2 1.9v.6M12 17.6v.1",
  dash: "M7 12h10",
  info: "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18zM12 8v.1M12 11v5",
  alert: "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18zM12 7.5v5.5M12 16.5v.1",
  chevron: "M6 9l6 6 6-6",
  scale: "M12 4v16M5 20h14M6 8h12M6 8l-3 6a3 3 0 0 0 6 0zM18 8l-3 6a3 3 0 0 0 6 0z",
  doc: "M7 3h7l5 5v13H7zM14 3v5h5M10 13h6M10 17h6",
  search: "M10.5 5a5.5 5.5 0 1 0 0 11a5.5 5.5 0 1 0 0-11zM15 15l4.5 4.5",
  text: "M4 6h16M4 12h10M4 18h7",
  server: "M4 5h16v5H4zM4 14h16v5H4zM8 7.5v.1M8 16.5v.1",
  book: "M5 4h10a4 4 0 0 1 4 4v12H9a4 4 0 0 1-4-4zM5 16a4 4 0 0 1 4-4h10",
  checks: "M4 12l3 3 6-7M11 15l1.5 1.5L20 8",
  clock: "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18zM12 7v5l3 2",
  layers: "M12 3l9 5-9 5-9-5zM3 13l9 5 9-5",
  slash: "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18zM5.6 5.6l12.8 12.8",
  chart: "M4 20V10M10 20V4M16 20v-7M22 20H2",
};
function icon(name, cls) {
  return s("svg", { viewBox: "0 0 24 24", class: cls || null, "aria-hidden": "true" }, s("path", { d: ICONS[name] }));
}
const titled = (iconName, title, right) => h("div", { class: "card-head" },
  h("div", { class: "title-icon" }, h("span", { class: "ti" }, icon(iconName)), h("h3", { text: title })), right || null);

// ------------------------------------------------------------------ labels
const LANG = { en: "English", ms: "Malay" };
const langName = (l) => LANG[l] || (l ? l.toUpperCase() : "unknown");
const VERDICT = {
  True: { icon: "check", color: "var(--good)", sub: "The wording reads like real news and the evidence found is consistent with it." },
  False: { icon: "cross", color: "var(--critical)", sub: "Likely misinformation: the wording and/or the evidence point to fake news." },
  Uncertain: { icon: "question", color: "var(--warning)", sub: "The signals are too weak or conflicting for a verdict. Read the evidence below before deciding." },
};
const verdictInfo = (v) => VERDICT[v] || { icon: "dash", color: "var(--none)", sub: "" };
const SOURCE = { wikipedia: "Wikipedia", google_news: "Google News", sebenarnya: "Sebenarnya.my", google_factcheck: "Google Fact Check" };
const NLI = {
  entailment: { label: "Supports", legend: "supports the claim", color: "var(--pol-support)", cls: "support" },
  neutral: { label: "Neutral", legend: "is neutral", color: "var(--pol-neutral)", cls: "" },
  contradiction: { label: "Contradicts", legend: "contradicts it", color: "var(--pol-contra)", cls: "contra" },
};
const CRED = {
  trusted: "Trusted outlet", fact_checker: "Fact-checker", government: "Government", academic: "Academic",
  low_credibility: "Low credibility", unknown: "Unknown source",
};
const STEP_NAMES = {
  language_detection: "Language", classifier: "Classifier", claim_extraction: "Claims", retrieval: "Evidence search",
  semantic_matching: "Matching", nli: "NLI", credibility: "Credibility", fusion: "Fusion",
};

// ------------------------------------------------------------------ state
let SYSTEM = null;          // /system
let EXAMPLES = [];          // /static/examples.json (scripts/build_dashboard_examples.py)
let activeExample = null;   // the example loaded in the text box, until the text is edited
let lastStats = null;

// ------------------------------------------------------------------ theme
(function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem("theme"); } catch (_) { /* storage blocked */ }
  if (saved === "light" || saved === "dark") document.documentElement.dataset.theme = saved;
  $("#theme-toggle").addEventListener("click", () => {
    const current = document.documentElement.dataset.theme
      || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const next = current === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch (_) { /* ignore */ }
  });
})();

// ------------------------------------------------------------------ tabs
function showTab(name) {
  for (const t of ["verify", "analytics"]) {
    $(`#tab-${t}`).setAttribute("aria-selected", String(t === name));
    $(`#view-${t}`).hidden = t !== name;
  }
  if (name === "analytics") loadStats();
}
$("#tab-verify").addEventListener("click", () => showTab("verify"));
$("#tab-analytics").addEventListener("click", () => showTab("analytics"));

// ------------------------------------------------------------------ system status
async function loadSystem() {
  const pill = $("#system-pill");
  try {
    const r = await fetch("/system");
    SYSTEM = await r.json();
    pill.replaceChildren(
      h("span", { class: `dot ${SYSTEM.models_ready ? "ok" : "wait"}` }),
      SYSTEM.models_ready ? `Ready · ${SYSTEM.system_version}` : `Loading models · ${SYSTEM.system_version}`);
    pill.title = `System ${SYSTEM.system_version}. Final score = ${SYSTEM.w1} × classifier + ${SYSTEM.w2} × evidence. ` +
      `Google Fact Check API ${SYSTEM.fact_check_api ? "enabled" : "not configured"}.`;
    updateWordCount();
  } catch (e) {
    pill.replaceChildren(h("span", { class: "dot" }), "Server not reachable");
  }
}

// ------------------------------------------------------------------ input
const textarea = $("#article");
const verifyBtn = $("#verify-btn");
const countWords = (t) => (t.match(/[\p{L}\p{N}]+/gu) || []).length;   // close to the server's count

function updateWordCount() {
  const n = countWords(textarea.value);
  const min = SYSTEM ? SYSTEM.min_words : 50, max = SYSTEM ? SYSTEM.max_words : 5000;
  const ok = n >= min && n <= max;
  const el = $("#word-count");
  el.textContent = n === 0 ? `${min}–${max.toLocaleString()} words`
    : n < min ? `${n} words · at least ${min} needed`
    : n > max ? `${n.toLocaleString()} words · max ${max.toLocaleString()}`
    : `${n.toLocaleString()} words`;
  el.classList.toggle("bad", n > 0 && !ok);
  el.classList.toggle("ok", ok);
  verifyBtn.disabled = !ok || verifyBtn.dataset.busy === "1";
}
textarea.addEventListener("input", () => { setActiveExample(null); updateWordCount(); });
textarea.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && !verifyBtn.disabled) runVerify();
});
$("#clear-btn").addEventListener("click", () => {
  textarea.value = "";
  setActiveExample(null);
  updateWordCount();
  $("#results").hidden = true;
  $("#status-area").replaceChildren();
  textarea.focus();
});
verifyBtn.addEventListener("click", runVerify);
const setBusy = (busy) => {
  verifyBtn.dataset.busy = busy ? "1" : "0";
  verifyBtn.querySelector("span").textContent = busy ? "Checking…" : "Check article";
  document.querySelectorAll(".example-btn").forEach((b) => { b.disabled = busy; });
  updateWordCount();
};

// ------------------------------------------------------------------ verify
async function runVerify() {
  const article = textarea.value;
  const example = activeExample;
  const status = $("#status-area");
  const started = Date.now();
  const elapsed = h("b", { text: "0 s" });
  status.replaceChildren(h("div", { class: "card" },
    h("div", { class: "loading-head" }, h("h3", { text: "Checking the article…" }), elapsed),
    h("div", { class: "indeterminate", role: "progressbar", "aria-label": "Checking" }),
    h("ul", { class: "steps" },
      h("li", { text: "Detecting the language and reading the wording" }),
      h("li", { text: `Picking the ${SYSTEM ? SYSTEM.claims_per_article : 3} most check-worthy claims` }),
      h("li", { text: "Searching Wikipedia, Google News, Sebenarnya.my and Google Fact Check" }),
      h("li", { text: "Matching passages, running NLI, scoring sources, combining" })),
    h("div", { class: "hint", text: "Usually 10–40 seconds, mostly waiting for the evidence sources. Malay claims are also searched in English." })));
  const timer = setInterval(() => { elapsed.textContent = `${Math.round((Date.now() - started) / 1000)} s`; }, 500);
  setBusy(true);
  $("#results").hidden = true;
  status.scrollIntoView({ behavior: "smooth", block: "nearest" });
  try {
    const resp = await fetch("/verify", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ article }),
    });
    const body = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(errorText(body, resp.status));
    status.replaceChildren();
    renderResults(body, example);
    if (!SYSTEM || !SYSTEM.models_ready) loadSystem();
  } catch (e) {
    status.replaceChildren(h("div", { class: "alert error", role: "alert" },
      icon("alert"), h("div", {}, h("b", { text: "Could not check this article. " }), e.message)));
  } finally {
    clearInterval(timer);
    setBusy(false);
  }
}

function errorText(body, code) {
  if (typeof body.detail === "string") return body.detail;
  if (Array.isArray(body.detail)) return body.detail.map((d) => d.msg).join("; ");
  return code ? `The server answered with status ${code}.` : "The server could not be reached.";
}

// ------------------------------------------------------------------ examples
async function loadExamples() {
  try {
    const resp = await fetch("/static/examples.json", { cache: "no-store" });
    if (!resp.ok) return;
    EXAMPLES = await resp.json();
  } catch (_) { return; }
  const box = $("#examples");
  box.append(...EXAMPLES.map(exampleButton));
  box.hidden = EXAMPLES.length === 0;
}

function exampleButton(ex) {
    return h("button", {
      class: "example-btn", type: "button", "data-id": ex.id, "aria-pressed": "false",
      title: `${ex.title}\n${ex.source[0].toUpperCase() + ex.source.slice(1)} · ${ex.n_words} words\nClick to load and check it`,
      onclick: () => runExample(ex),
    }, h("span", { class: `lang-tag ${ex.label === "Real" ? "real" : "fake"}`, text: ex.lang.toUpperCase() }), ex.name);
}

function setActiveExample(ex) {
  activeExample = ex;
  document.querySelectorAll(".example-btn").forEach((b) => b.setAttribute("aria-pressed", String(!!ex && b.dataset.id === ex.id)));
}

function runExample(ex) {
  if (verifyBtn.dataset.busy === "1") return;
  textarea.value = ex.article;
  setActiveExample(ex);
  updateWordCount();
  runVerify();
}

function exampleBanner(r, ex) {
  const expected = ex.label === "Real" ? "True" : "False";
  const [cls, outcome] = r.verdict === expected ? ["match-yes", "The verdict matches the known label."]
    : r.verdict === "Uncertain" ? ["match-unsure", "The system gave no verdict for this one."]
    : ["match-no", "The verdict does not match the known label."];
  const url = safeUrl(ex.url);
  return h("div", { class: "card example-banner" }, icon("book"),
    h("div", {},
      h("div", {}, h("b", { text: "Example article" }), ` · known label `, h("b", { text: ex.label }), ` (${ex.source}). `,
        h("span", { class: cls, text: outcome })),
      h("div", { class: "muted" }, ex.note ? `${ex.note} A live result can change because the evidence found online changes.`
        : "From the evaluation dataset's test half. A live result can differ from the evaluation run because the evidence found online changes.",
        url ? [" ", h("a", { href: url, target: "_blank", rel: "noopener noreferrer", text: "Original article ↗" })] : null)));
}

// ------------------------------------------------------------------ results
function renderResults(r, example) {
  const out = $("#results");
  const known = r.verdict in VERDICT;
  const parts = [example ? exampleBanner(r, example) : null, verdictCard(r)];
  if (known && r.figure_check) parts.push(figureCard(r));
  if (known && r.fusion && r.fusion.verdict) parts.push(breakdownCard(r));
  const side = [];
  if (r.explanation && known) side.push(h("div", { class: "card" }, titled("text", "Explanation"), h("p", { class: "explanation", text: r.explanation })));
  if (r.classifier && r.classifier.top_terms) side.push(keywordsCard(r));
  if (side.length) parts.push(h("div", { class: "grid-2", style: { marginBottom: "16px" } }, side));
  if (r.claims && r.claims.length) parts.push(claimsCard(r));
  if ((r.source_status && Object.keys(r.source_status).length) || (r.timings_s && r.timings_s.total !== undefined)) parts.push(moreCard(r));
  out.replaceChildren(...parts.filter(Boolean));
  out.hidden = false;
  out.scrollIntoView({ behavior: "smooth", block: "start" });
}

function thresholds(r) {
  const f = r.fusion || {};
  const sys = SYSTEM || { true_threshold: 0.51, false_threshold: 0.49, no_evidence_margin: 0.65 };
  if (f.evidence_score === null && f.p_real !== null && f.p_real !== undefined) {
    return { lo: 1 - sys.no_evidence_margin, hi: sys.no_evidence_margin, classifierOnly: true };
  }
  return { lo: sys.false_threshold, hi: sys.true_threshold, classifierOnly: false };
}

function verdictCard(r) {
  const info = verdictInfo(r.verdict);
  const known = r.verdict in VERDICT;
  const nEvidence = (r.evidence || []).length;
  const left = h("div", {},
    h("div", { class: "verdict" },
      h("div", { class: "verdict-icon" }, icon(info.icon)),
      h("div", {}, h("div", { class: "verdict-kicker", text: "Verdict" }), h("div", { class: "verdict-label", text: r.verdict }))),
    info.sub ? h("div", { class: "verdict-sub", text: info.sub }) : null);
  const fact = (label, value) => h("div", { class: "fact" }, h("div", { class: "fact-label", text: label }), h("div", { class: "fact-value", text: value }));
  const facts = h("div", { class: "facts" },
    fact("Confidence", known ? pct(r.confidence) : "–"),
    fact("Final score", known ? fmt(r.final_score) : "–"),
    fact("Language", `${langName(r.language)}`),
    fact("Claims checked", String((r.claims || []).length)),
    fact("Evidence passages", String(nEvidence)));
  const right = known ? gauge(r) : h("p", { class: "muted", text: r.explanation || "" });
  return h("div", { class: `card verdict-card ${known ? "v-" + r.verdict : "v-other"}` },
    h("div", { class: "verdict-top" }, left, right), facts);
}

function gauge(r) {
  const t = thresholds(r);
  const tint = (c) => `color-mix(in srgb, ${c} 38%, var(--surface))`;
  const score = clamp01(r.final_score);
  return h("div", { class: "gauge" },
    h("div", { class: "gauge-track", role: "img",
      "aria-label": `Final score ${fmt(r.final_score)} on a scale from 0 (fake) to 1 (real); False below ${fmt(t.lo)}, True above ${fmt(t.hi)}` },
      h("div", { class: "gauge-zone", style: { width: `${t.lo * 100}%`, background: tint("var(--critical)") } }),
      h("div", { class: "gauge-zone", style: { width: `${(t.hi - t.lo) * 100}%`, background: tint("var(--warning)") } }),
      h("div", { class: "gauge-zone", style: { flex: "1", background: tint("var(--good)") } }),
      h("div", { class: "gauge-bubble", style: { left: `${score * 100}%` }, text: fmt(r.final_score) }),
      h("div", { class: "gauge-pin", style: { left: `${score * 100}%` } })),
    h("div", { class: "gauge-scale" }, h("span", { text: "0 · fake" }), h("span", { text: "0.5" }), h("span", { text: "real · 1" })),
    h("div", { class: "gauge-legend" },
      h("span", {}, h("span", { class: "swatch", style: { background: "var(--critical)" } }), `False ≤ ${fmt(t.lo)}`),
      r.verdict === "Uncertain" ? h("span", {}, h("span", { class: "swatch", style: { background: "var(--warning)" } }), "Uncertain") : null,
      h("span", {}, h("span", { class: "swatch", style: { background: "var(--good)" } }), `True ≥ ${fmt(t.hi)}`)),
    h("div", { class: "gauge-mode", text: t.classifierOnly ? "No relevant evidence was found, so the classifier decided alone (wider thresholds)."
      : "Score combines the classifier and the evidence." }));
}

// ------------------------------------------------------------------ figure check (final system)
const NUM_RE = /(?<![\d.])\d+(?:,\d{3})*(?:\.\d+)?/g;
function markNumbers(text, cls) {
  const out = [];
  let last = 0;
  for (const m of text.matchAll(NUM_RE)) {
    if (m.index > last) out.push(text.slice(last, m.index));
    out.push(h("mark", { class: `fig ${cls}`, text: m[0] }));
    last = m.index + m[0].length;
  }
  out.push(text.slice(last));
  return out;
}

function figureCard(r) {
  const fc = r.figure_check;
  const [ic, label, cls, text] = {
    conflict: ["cross", "Figures changed", "contra", "A credible source states the same sentence with different figures (more than 5% apart; dates and years are ignored when other figures exist), so the article is marked False."],
    match: ["check", "Figures match", "support", "The article's numbers match the same sentences in a credible source."],
    no_comparable_sentence: ["dash", "Nothing to compare", "", "The source pages were read, but none states the article's sentences that contain numbers."],
    no_page: ["dash", "Source page not readable", "", "The closest credible sources could not be read (blocked or paywalled)."],
    no_source: ["dash", "No close credible source", "", "No credible source carries the same story closely enough to compare figures."],
  }[fc.status] || ["dash", fc.status, "", ""];
  const pair = (f) => {
    const url = safeUrl(f.url);
    return h("div", { class: `fig-pair ${f.kind}` },
      h("div", { class: "fig-side" }, h("div", { class: "fig-who", text: "This article" }),
        h("p", {}, markNumbers(f.article_sentence, f.kind === "conflict" ? "bad" : "ok"))),
      h("div", { class: "fig-side" },
        h("div", { class: "fig-who" }, `${f.domain} · credibility ${fmt(f.credibility)} `,
          url ? h("a", { href: url, target: "_blank", rel: "noopener noreferrer", text: "page ↗" }) : null),
        h("p", {}, markNumbers(f.source_sentence, "ok"))));
  };
  const shown = [...fc.conflicts, ...fc.matches.slice(0, Math.max(0, 3 - fc.conflicts.length))];
  return h("div", { class: "card" },
    titled("checks", "Figure check", h("span", { class: `pill ${cls}` }, icon(ic), label)),
    h("p", { class: "fig-text", text: text }),
    shown.map(pair),
    h("p", { class: "muted fig-foot", text: `Pages of the closest credible matches read: ${fc.pages_read} of ${fc.pages_tried}. ` +
      "Each sentence of the article that contains numbers is compared with the same sentence on those pages." }));
}

function breakdownCard(r) {
  const f = r.fusion;
  const sys = SYSTEM || { w1: f.w1, w2: f.w2 };
  const t = thresholds(r);
  const nClaims = (r.claims || []).length;
  const bar = (v) => h("div", { class: "term-bar" }, h("span", { style: { width: `${clamp01(v) * 100}%` } }), h("i"));
  const term = (label, value, weight, empty) => h("div", { class: `term${empty ? " empty" : ""}` },
    h("div", { class: "term-label", text: label }),
    h("div", { class: "term-value", text: empty ? "not used" : fmt(value) }),
    empty ? null : bar(value),
    h("div", { class: "term-weight", text: weight }));
  const hasP = f.p_real !== null && f.p_real !== undefined;
  const hasE = f.evidence_score !== null && f.evidence_score !== undefined;
  const classifierTerm = term(`Classifier · how real the wording reads`, f.p_real,
    hasP ? `× ${fmt(f.w1)} = ${fmt(f.p_real * f.w1, 3)}` : "no model for this language", !hasP);
  const evidenceTerm = term(`Evidence · ${hasE ? `${plural(f.n_evidence, "passage")}, ${plural(nClaims, "claim")}` : "none relevant"}`,
    f.evidence_score, hasE ? `× ${fmt(f.w2)} = ${fmt(f.evidence_score * f.w2, 3)}` : "no passage matched closely enough", !hasE);
  const ov = f.override;
  const finalTerm = h("div", { class: "term final" },
    h("div", { class: "term-label", text: ov ? "Final score · after the figure check" : "Final score" }),
    h("div", { class: "term-value", text: fmt(f.final_score) }), bar(f.final_score),
    h("div", { class: "term-weight", text: ov ? `0.5 × (1 − s), s = 1 − (1 − ${fmt(ov.precision)})^${ov.sources} = ${fmt(ov.strength)} · was ${fmt(ov.score_before)}`
      : `True ≥ ${fmt(t.hi)} · False ≤ ${fmt(t.lo)}` }));
  const formula = t.classifierOnly
    ? h("p", { class: "formula" }, "No relevant evidence was found, so the classifier decides alone: ",
        h("b", { text: `True if P ≥ ${fmt(t.hi)}, False if P ≤ ${fmt(t.lo)}` }), ".")
    : h("p", { class: "formula" }, h("b", { text: `Final = ${fmt(sys.w1)} × P + ${fmt(sys.w2)} × E.` }),
        " P is the classifier's probability that the article is real; E is the evidence score, where 0.5 means neutral, above supports and below refutes.");
  const notes = (f.notes || []).length ? h("div", { class: "notes" },
    f.notes.map((n) => h("span", { class: "note" }, icon("info"), n[0].toUpperCase() + n.slice(1)))) : null;
  return h("div", { class: "card" },
    titled("scale", "How the score was reached", h("span", { class: "muted", text: `System ${r.system_version}` })),
    h("div", { class: "equation" }, classifierTerm, h("div", { class: "op", text: "+" }), evidenceTerm, h("div", { class: "op", text: "=" }), finalTerm),
    formula, notes);
}

function keywordsCard(r) {
  const tt = r.classifier.top_terms || {};
  const col = (cls, title, color, terms) => h("div", { class: `kw-col ${cls}`, style: { marginBottom: "14px" } },
    h("h4", {}, h("span", { class: "swatch", style: { background: color } }), title),
    terms && terms.length
      ? h("div", { class: "chips" }, terms.map(([w, c]) => h("span", { class: "chip" }, w, h("small", { text: signed(c) }))))
      : h("div", { class: "empty", text: "None" }));
  return h("div", { class: "card" },
    titled("doc", "Words that drove the classifier", h("span", { class: "muted", text: `P(real) = ${fmt(r.classifier.p_real)}` })),
    col("kw-real", "Pushed towards real", "var(--pol-support)", tt.real),
    col("kw-fake", "Pushed towards fake", "var(--pol-contra)", tt.fake),
    h("p", { class: "kw-note", style: { marginTop: 0 }, text: "What the classifier reacted to in the text, not whether the facts are right." }));
}

function claimsCard(r) {
  const claims = r.claims;
  const total = (r.evidence || []).length;
  return h("div", { class: "card" },
    titled("search", "Claims checked against evidence",
      h("span", { class: "muted", text: `${plural(claims.length, "claim")} · ${plural(total, "matching passage")}` })),
    h("div", { class: "legend-row" }, "Each passage is read by the NLI model:",
      Object.values(NLI).map((n) => h("span", {}, h("span", { class: "swatch", style: { background: n.color } }), n.label))),
    claims.map((c, i) => claimBlock(r, c, i)));
}

function claimBlock(r, c, i) {
  const ev = (r.evidence || []).filter((e) => e.claim === c.text)
    .sort((a, b) => b.credibility * b.similarity ** 4 - a.credibility * a.similarity ** 4);
  let lean = null;
  if (c.evidence_raw !== null && c.evidence_raw !== undefined) {
    const v = c.evidence_raw;
    const [cls, txt] = v >= 0.1 ? ["pos", `evidence supports ${signed(v)}`] : v <= -0.1 ? ["neg", `evidence refutes ${signed(v)}`] : ["zero", `no clear lean ${signed(v)}`];
    lean = h("span", { class: `lean ${cls}`, title: "Credibility- and similarity-weighted support, from −1 (refutes) to +1 (supports)", text: txt });
  }
  const query = h("div", { class: "query-box" },
    h("div", {}, "Searched for: ", h("b", { text: c.query || "–" })),
    c.translated ? h("div", {}, `${c.query_ms ? "Malay" : "English"} translation (NLLB): `, h("b", { text: c.translated })) : null,
    c.query_en ? h("div", {}, "Also searched in English: ", h("b", { text: c.query_en })) : null,
    c.query_ms ? h("div", {}, "Also searched in Malay: ", h("b", { text: c.query_ms })) : null);
  return h("details", { class: "claim", open: i === 0 },
    h("summary", {},
      h("span", { class: "claim-num", text: String(i + 1) }),
      h("div", {}, h("div", { class: "claim-text", text: c.text }),
        h("div", { class: "claim-meta" }, h("span", { text: `${c.n_retrieved} found · ${c.n_evidence} matched` }), lean)),
      s("svg", { class: "chev", viewBox: "0 0 24 24", "aria-hidden": "true" }, s("path", { d: ICONS.chevron }))),
    h("div", { class: "claim-body" }, query,
      ev.length ? ev.map((e) => evidenceItem(r, e))
        : h("p", { class: "empty", text: "No passage matched this claim closely enough to count as evidence." })));
}

function evidenceItem(r, e) {
  const nli = NLI[e.nli_label] || NLI.neutral;
  const url = safeUrl(e.url);
  const title = e.title || e.domain || SOURCE[e.source] || e.source;
  const sc = e.nli_scores || {};
  const crossLang = e.lang && r.language && e.lang !== r.language;
  const lowCred = e.credibility_category === "low_credibility";
  const sourceName = SOURCE[e.source] || e.source;
  const showDomain = e.domain && sourceName.toLowerCase() !== e.domain.toLowerCase();
  return h("div", { class: `ev ${e.nli_label}` },
    h("div", { class: "ev-head" },
      h("span", { class: `pill ${nli.cls}` }, h("span", { class: "swatch", style: { background: nli.color } }), nli.label),
      h("span", { class: `pill${lowCred ? " low" : ""}`, title: e.credibility_reason || "" },
        `${CRED[e.credibility_category] || e.credibility_category} · ${fmt(e.credibility)}`),
      crossLang ? h("span", { class: "pill lang", text: `${langName(e.lang)} evidence` }) : null,
      e.rating ? h("span", { class: "pill", text: `Rated: ${e.rating}` }) : null,
      h("span", { class: "src", text: [sourceName, showDomain ? e.domain : null, e.published ? formatDate(e.published) : null].filter(Boolean).join(" · ") })),
    url ? h("a", { class: "ev-title", href: url, target: "_blank", rel: "noopener noreferrer", text: title })
      : h("span", { class: "ev-title", text: title }),
    e.passage && e.passage !== e.title ? h("p", { class: "ev-passage", text: e.passage }) : null,
    h("div", { class: "ev-foot" },
      h("span", {}, "Similarity ", h("b", { text: fmt(e.similarity) })),
      h("span", { class: "nli-mini", title: `Supports ${fmt(sc.entailment)} · Neutral ${fmt(sc.neutral)} · Contradicts ${fmt(sc.contradiction)}` },
        "NLI",
        h("span", { class: "nli-bar", role: "img",
          "aria-label": `supports ${pct(sc.entailment || 0)}, neutral ${pct(sc.neutral || 0)}, contradicts ${pct(sc.contradiction || 0)}` },
          ["entailment", "neutral", "contradiction"].map((k) => h("span", { style: { width: `${(sc[k] || 0) * 100}%`, background: NLI[k].color } }))),
        `${fmt(sc.entailment)} / ${fmt(sc.neutral)} / ${fmt(sc.contradiction)}`),
      h("span", {}, "Support used ", h("b", { text: signed(e.support) }))),
    readingNote(e),
    e.credibility_reason ? h("div", { class: "cred-reason", text: e.credibility_reason }) : null);
}

// Experimental "clauses" NLI option only: which reading of the passage was used
function readingNote(e) {
  if (!e.nli_reading || e.nli_reading === "claim") return null;
  return e.nli_reading === "main_clause"
    ? h("div", { class: "cred-reason", text: `Read against the claim's main clause: "${e.nli_text}"` })
    : h("div", { class: "cred-reason", text: "Read in reverse: does the claim imply this passage?" });
}

function formatDate(str) {
  const d = new Date(str);
  return Number.isNaN(d.getTime()) ? str : d.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
}

function sourceLabel(name) {
  // "wikipedia (en)" = the same source searched with the claim's English translation (Malay claims only)
  const m = /^(.*) \((\w+)\)$/.exec(name);
  return m ? `${SOURCE[m[1]] || m[1]} · ${langName(m[2])} search` : (SOURCE[name] || name);
}

function moreCard(r) {
  const body = [];
  const entries = Object.entries(r.source_status || {});
  if (entries.length) {
    body.push(h("div", { class: "sources" }, entries.map(([name, status]) => {
      const parts = status.split("; ");
      const found = parts.reduce((a, p) => a + (Number((/\((\d+)\)/.exec(p) || [])[1]) || 0), 0);
      const err = parts.some((p) => p.startsWith("error")), skip = parts.every((p) => p === "skipped");
      let note = "";
      if (skip && name.startsWith("google_factcheck") && SYSTEM && !SYSTEM.fact_check_api) note = "API key not set on this server";
      else if (skip && name === "sebenarnya" && r.language !== "ms") note = "Searched for Malay claims only";
      else if (err) note = "Failed or timed out for a claim; the check continued without it";
      return h("div", { class: "source" },
        h("div", { class: "source-name" }, h("span", { class: `dot ${err ? "err" : skip ? "skip" : "ok"}` }), sourceLabel(name)),
        h("div", { class: "source-status", text: skip ? "skipped" : `${plural(found, "result")} · per claim: ${parts.join(", ")}` }),
        note ? h("div", { class: "source-note", text: note }) : null);
    })));
  }
  const t = r.timings_s || {};
  if (t.total !== undefined) {
    const steps = Object.entries(t).filter(([k]) => k !== "total" && t[k] > 0.05);
    body.push(h("div", { class: "timing" },
      h("div", { class: "timing-title", text: "Where the time went" }),
      h("div", { class: "timing-bar" }, steps.map(([k, v], i) => {
        const seg = h("span", { class: i % 2 ? "alt" : "", style: { width: `${(v / t.total) * 100}%` } });
        hover(seg, () => [h("b", { text: STEP_NAMES[k] || k }), h("br"), `${v.toFixed(1)} s (${pct(v / t.total)})`]);
        return seg;
      })),
      h("div", { class: "timing-legend" },
        steps.map(([k, v]) => h("span", {}, `${STEP_NAMES[k] || k} `, h("b", { text: `${v.toFixed(1)} s` }))),
        h("span", { text: `· saved as check #${r.request_id ?? "–"}` }))));
  }
  const nSources = entries.length;
  return h("details", { class: "card more" },
    h("summary", {},
      h("div", { class: "title-icon" }, h("span", { class: "ti" }, icon("server")), h("h3", { text: "Sources and timing" })),
      h("div", { style: { display: "flex", alignItems: "center", gap: "10px" } },
        h("span", { class: "muted", style: { fontSize: "13px" }, text: [t.total !== undefined ? `${t.total.toFixed(1)} s` : null, nSources ? plural(nSources, "source") : null].filter(Boolean).join(" · ") }),
        s("svg", { class: "chev", viewBox: "0 0 24 24", "aria-hidden": "true", style: { marginTop: 0 } }, s("path", { d: ICONS.chevron })))),
    h("div", { class: "more-body" }, body));
}

// ------------------------------------------------------------------ analytics
async function loadStats() {
  const box = $("#analytics");
  if (!lastStats) box.replaceChildren(h("p", { class: "muted", text: "Loading…" }));
  try {
    const resp = await fetch("/stats");
    if (!resp.ok) throw new Error(`status ${resp.status}`);
    lastStats = await resp.json();
    renderStats(lastStats);
  } catch (e) {
    box.replaceChildren(h("div", { class: "alert error" }, icon("alert"), `Could not load analytics (${e.message}).`));
  }
}
$("#refresh-stats").addEventListener("click", loadStats);

function renderStats(st) {
  const box = $("#analytics");
  const tile = (ic, label, value, sub) => h("div", { class: "tile" },
    h("div", { class: "tile-label" }, icon(ic), label), h("div", { class: "tile-value", text: value }),
    sub ? h("div", { class: "tile-sub", text: sub }) : null);
  const v = st.verdicts;
  const tiles = h("div", { class: "tiles" },
    tile("checks", "Checks run", st.total_checks.toLocaleString(),
      st.total_checks ? `${v.True} True · ${v.False} False` + (v.Uncertain ? ` · ${v.Uncertain} Uncertain` : "") : "none yet"),
    tile("clock", "Average time per check", st.avg_seconds === null ? "–" : `${st.avg_seconds} s`, "language detection to verdict"),
    tile("layers", "Average evidence passages", st.avg_evidence === null ? "–" : String(st.avg_evidence), "per article"),
    tile("slash", "Inputs rejected", String(st.rejected), st.errors ? `${plural(st.errors, "failed check")}` : "too short, too long or empty"));
  if (!st.total_checks && !st.recent.length) {
    box.replaceChildren(tiles, h("div", { class: "card empty-state" }, icon("chart"),
      h("div", { text: "No checks yet. Verify an article and it will appear here." })));
    return;
  }
  box.replaceChildren(tiles,
    h("div", { class: "grid-2", style: { marginBottom: "16px" } }, verdictChartCard(st), perDayCard(st)),
    recentCard(st));
}

// ---- chart: verdicts by language (horizontal stacked bars, status colours with icon + label)
const ALL_VERDICTS = ["True", "False", "Uncertain"];
let VERDICT_ORDER = ALL_VERDICTS;
function verdictChartCard(st) {
  // Uncertain is shown only if some check actually returned it
  VERDICT_ORDER = ALL_VERDICTS.filter((k) => k !== "Uncertain" || Object.values(st.by_language).some((d) => d[k]));
  const langs = Object.keys(st.by_language).sort((a, b) => (a === "en" ? -1 : b === "en" ? 1 : a.localeCompare(b)));
  const body = h("div", {});
  let asTable = false;
  const toggle = h("button", { class: "view-toggle", type: "button", text: "Show table",
    onclick: () => { asTable = !asTable; toggle.textContent = asTable ? "Show chart" : "Show table"; draw(); } });
  const legend = h("div", { class: "legend-row", style: { margin: "0 0 10px" } },
    VERDICT_ORDER.map((k) => h("span", { class: "verdict-cell" },
      h("span", { class: "swatch", style: { background: VERDICT[k].color, marginRight: 0 } }), k)));
  function draw() {
    if (asTable) {
      body.replaceChildren(h("div", { class: "table-wrap" }, h("table", {},
        h("thead", {}, h("tr", {}, h("th", { text: "Language" }), VERDICT_ORDER.map((k) => h("th", { class: "num", text: k })), h("th", { class: "num", text: "Total" }))),
        h("tbody", {}, langs.map((l) => {
          const d = st.by_language[l];
          return h("tr", {}, h("td", { text: langName(l) }), VERDICT_ORDER.map((k) => h("td", { class: "num", text: d[k] })),
            h("td", { class: "num", text: VERDICT_ORDER.reduce((a, k) => a + d[k], 0) }));
        })))));
      return;
    }
    body.replaceChildren();
    const W = Math.max(body.clientWidth || 400, 260), labelW = 64, valueW = 36, rowH = 44, barH = 22;
    const H = langs.length * rowH + 4;
    const max = Math.max(1, ...langs.map((l) => VERDICT_ORDER.reduce((a, k) => a + st.by_language[l][k], 0)));
    const plotW = W - labelW - valueW;
    const svg = s("svg", { class: "chart", width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img",
      "aria-label": "Verdicts by language: " + langs.map((l) => `${langName(l)} ` + VERDICT_ORDER.map((k) => `${st.by_language[l][k]} ${k}`).join(", ")).join("; ") });
    const defs = s("defs");
    svg.append(defs);
    langs.forEach((l, i) => {
      const d = st.by_language[l];
      const total = VERDICT_ORDER.reduce((a, k) => a + d[k], 0);
      const y = i * rowH + (rowH - barH) / 2;
      const barW = (total / max) * plotW;
      const clipId = `clip-v-${i}`;
      const r = Math.min(4, barW / 2);
      defs.append(s("clipPath", { id: clipId }, s("path", {
        d: `M${labelW},${y} H${labelW + barW - r} Q${labelW + barW},${y} ${labelW + barW},${y + r} V${y + barH - r} Q${labelW + barW},${y + barH} ${labelW + barW - r},${y + barH} H${labelW} Z` })));
      svg.append(s("text", { x: 0, y: y + barH / 2 + 4, text: langName(l) }));
      const g = s("g", { "clip-path": `url(#${clipId})` });
      let x = labelW;
      VERDICT_ORDER.forEach((k) => {
        if (!d[k]) return;
        const w = (d[k] / max) * plotW;
        const isLast = VERDICT_ORDER.slice(VERDICT_ORDER.indexOf(k) + 1).every((n) => !d[n]);
        const rect = s("rect", { x, y, width: Math.max(w - (isLast ? 0 : 2), 0.5), height: barH, fill: VERDICT[k].color });
        g.append(rect);
        hover(rect, () => [h("b", { text: `${langName(l)} · ${k}` }), h("br"), `${d[k]} of ${total} checks (${pct(d[k] / total)})`]);
        x += w;
      });
      svg.append(g);
      svg.append(s("text", { class: "val", x: labelW + barW + 6, y: y + barH / 2 + 4, text: total }));
    });
    body.append(svg);
  }
  const card = h("div", { class: "card" }, titled("chart", "Verdicts by language", toggle), legend, body);
  requestAnimationFrame(draw);
  return card;
}

// ---- chart: checks per day (single-series columns)
function perDayCard(st) {
  const body = h("div", {});
  function draw() {
    body.replaceChildren();
    const data = st.per_day;
    const W = Math.max(body.clientWidth || 400, 260), H = 180, left = 28, bottom = 22, top = 16;
    const plotW = W - left, plotH = H - top - bottom;
    const maxV = Math.max(...data.map((d) => d.count), 0);
    const step = maxV <= 4 ? 1 : Math.ceil(maxV / 4 / Math.pow(10, Math.floor(Math.log10(maxV / 4)))) * Math.pow(10, Math.floor(Math.log10(maxV / 4)));
    const top_ = Math.max(step * Math.ceil(maxV / step), step);
    const y = (v) => top + plotH - (v / top_) * plotH;
    const band = plotW / data.length, colW = Math.min(24, band * 0.6);
    const svg = s("svg", { class: "chart", width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img",
      "aria-label": "Checks per day: " + data.map((d) => `${d.date} ${d.count}`).join(", ") });
    for (let v = 0; v <= top_; v += step) {
      svg.append(s("line", { class: v ? "gridline" : "baseline", x1: left, x2: W, y1: y(v), y2: y(v) }));
      svg.append(s("text", { x: left - 6, y: y(v) + 4, "text-anchor": "end", text: v }));
    }
    const maxIdx = data.reduce((bi, d, i) => (d.count > data[bi].count ? i : bi), 0);
    data.forEach((d, i) => {
      const cx = left + band * i + band / 2;
      if (d.count) {
        const x0 = cx - colW / 2, y0 = y(d.count), y1 = y(0), r = Math.min(4, (y1 - y0) / 2, colW / 2);
        svg.append(s("path", { fill: "var(--series-1)",
          d: `M${x0},${y1} V${y0 + r} Q${x0},${y0} ${x0 + r},${y0} H${x0 + colW - r} Q${x0 + colW},${y0} ${x0 + colW},${y0 + r} V${y1} Z` }));
        if (i === maxIdx) svg.append(s("text", { class: "val", x: cx, y: y0 - 5, "text-anchor": "middle", text: d.count }));
      }
      const hit = s("rect", { x: left + band * i, y: top, width: band, height: plotH, fill: "transparent" });
      hover(hit, () => [h("b", { text: dayLabel(d.date, true) }), h("br"), plural(d.count, "check")]);
      svg.append(hit);
      const every = band < 34 ? Math.ceil(34 / band) : 1;
      if ((data.length - 1 - i) % every === 0) svg.append(s("text", { x: cx, y: H - 5, "text-anchor": "middle", text: dayLabel(d.date) }));
    });
    body.append(svg);
  }
  const card = h("div", { class: "card" },
    titled("clock", "Checks per day", h("span", { class: "muted", text: `last ${st.per_day.length} days (UTC)` })), body);
  requestAnimationFrame(draw);
  return card;
}
const dayLabel = (iso, long) => new Date(iso + "T00:00:00Z").toLocaleDateString(undefined,
  long ? { weekday: "short", day: "numeric", month: "short", timeZone: "UTC" } : { day: "numeric", month: "short", timeZone: "UTC" });

function recentCard(st) {
  const rows = st.recent.map((r) => {
    const verdict = r.status === "ok"
      ? h("span", { class: "verdict-cell" }, h("span", { class: "swatch", style: { background: verdictInfo(r.verdict).color, marginRight: 0 } }), r.verdict)
      : h("span", { class: "verdict-cell muted", title: r.message || "", text: r.status === "rejected" ? "Rejected input" : "Failed" });
    return h("tr", {},
      h("td", { text: new Date(r.created_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) }),
      h("td", { text: r.language ? langName(r.language) : "–" }),
      h("td", {}, verdict),
      h("td", { class: "num", text: r.final_score === null ? "–" : fmt(r.final_score) }),
      h("td", { class: "num", text: r.total_s === null ? "–" : `${r.total_s.toFixed(1)} s` }),
      h("td", { class: "preview-cell", title: r.preview || "", text: (r.preview || "").replace(/\s+/g, " ") }));
  });
  return h("div", { class: "card" },
    titled("doc", "Latest checks", h("span", { class: "muted", text: "first 160 characters of each article" })),
    h("div", { class: "table-wrap" }, h("table", {},
      h("thead", {}, h("tr", {}, ["When", "Language", "Verdict"].map((t) => h("th", { text: t })),
        h("th", { class: "num", text: "Score" }), h("th", { class: "num", text: "Time" }), h("th", { text: "Article" }))),
      h("tbody", {}, rows))));
}

// ------------------------------------------------------------------ tooltip
const tip = $("#tooltip");
function hover(el, content) {
  el.style.cursor = "default";
  el.addEventListener("mousemove", (e) => {
    tip.replaceChildren(...content());
    tip.hidden = false;
    const pad = 12, rect = tip.getBoundingClientRect();
    let x = e.clientX + pad, y = e.clientY + pad;
    if (x + rect.width > innerWidth - 8) x = e.clientX - rect.width - pad;
    if (y + rect.height > innerHeight - 8) y = e.clientY - rect.height - pad;
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  });
  el.addEventListener("mouseleave", () => { tip.hidden = true; });
}

let resizeTimer;
addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (!$("#view-analytics").hidden && lastStats) renderStats(lastStats);
  }, 150);
});

loadSystem();
loadExamples();
updateWordCount();
