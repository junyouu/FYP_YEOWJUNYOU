// Online demo: no server and no models. The dashboard (app.js, unchanged) asks the API for /system, /verify and
// /stats; this file answers those requests with results saved from the final system on the 4 dashboard examples
// (built by deploy/build_vercel_demo.py). Any other article gets a clear "demo only" message.
(() => {
  const realFetch = window.fetch.bind(window);
  const SAVED = "/static/demo";
  const norm = (s) => (s || "").replace(/\s+/g, " ").trim();
  let examples = null;
  const loadExamples = () => examples || (examples = realFetch("/static/examples.json").then((r) => r.json()));
  const reply = (body, status = 200) =>
    new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));

  window.fetch = async (input, init = {}) => {
    const path = new URL(typeof input === "string" ? input : input.url, location.href).pathname;
    if (path === "/system") return realFetch(`${SAVED}/system.json`);
    if (path === "/stats") return realFetch(`${SAVED}/stats.json`);
    if (path === "/verify") {
      let article = "";
      try { article = JSON.parse(init.body || "{}").article; } catch (_) { /* no body */ }
      const match = (await loadExamples()).find((e) => norm(e.article) === norm(article));
      await wait(700);
      if (!match) {
        return reply({ detail: "This online demo only shows saved results for the 4 example articles above. " +
          "Checking your own article needs the full system (models + evidence search), which runs on the " +
          "presenter's machine." }, 400);
      }
      return realFetch(`${SAVED}/results/${match.id}.json`);
    }
    return realFetch(input, init);
  };

  document.addEventListener("DOMContentLoaded", () => {
    fetch("/system").then((r) => r.json()).then((s) => {
      const main = document.querySelector("main");
      const note = document.createElement("div");
      note.className = "alert demo-banner";
      note.setAttribute("role", "note");
      note.innerHTML = "<div><b>Online demo.</b> Click one of the 4 examples to see the result the <b>" +
        s.system_version + "</b> system produced for it (saved on " + s.saved_on + "). " +
        "Checking your own article needs the full system, which is not hosted online.</div>";
      if (main) main.prepend(note);
    }).catch(() => {});
  });
})();
