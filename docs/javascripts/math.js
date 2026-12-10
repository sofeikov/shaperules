/* The mathematics of a page, typeset by KaTeX in the reader's browser.
 *
 * pymdownx.arithmatex (generic mode) writes `$...$` as a span and `$$...$$` as a div of class
 * `arithmatex`, holding the TeX between `\(`/`\)` or `\[`/`\]`. On a page with one, this file
 * loads KaTeX's style and script from a CDN, once, and typesets each. A page without one loads
 * nothing. With scripts off the TeX stays in place, readable as it is written.
 */
(() => {
  "use strict";
  // Material's instant navigation may evaluate this file again: set up once.
  if (window.__shaperulesMath) return;
  window.__shaperulesMath = true;

  const KATEX = "https://cdn.jsdelivr.net/npm/katex@0.19.1/dist/";
  const SCRIPT = { file: "katex.min.js", integrity: "sha384-a1WQdjRj162i159OYq041X6I4K8NenkrI09LlPmiHg0YOb7CR+wJOraXwK9abpnE" };
  const STYLE = { file: "katex.min.css", integrity: "sha384-WwGtaC6ywCHxA5cstpj/3+xIZvTez8dq2IcBQaXRkenHZ7FVVq1ZROtURwfbtTlG" };

  let loading = null;
  let link = null;

  // KaTeX's style. Material's instant navigation rebuilds the head of the page, so the link is
  // put back on each page with mathematics; the browser has the file by then.
  function style() {
    if (!link) {
      link = document.createElement("link");
      link.rel = "stylesheet";
      link.href = KATEX + STYLE.file;
      link.integrity = STYLE.integrity;
      link.crossOrigin = "anonymous";
    }
    if (!link.isConnected) document.head.append(link);
  }

  // KaTeX's script, fetched the first time a page needs it.
  function load() {
    if (!loading) {
      loading = new Promise((resolve, reject) => {
        const script = document.createElement("script");
        script.src = KATEX + SCRIPT.file;
        script.integrity = SCRIPT.integrity;
        script.crossOrigin = "anonymous";
        script.onload = () => resolve(window.katex);
        script.onerror = () => {
          loading = null;
          reject(new Error("KaTeX did not load"));
        };
        document.head.append(script);
      });
    }
    return loading;
  }

  // The TeX of one element, without the delimiters arithmatex put around it.
  function tex(node) {
    const text = node.textContent.trim();
    const display = text.startsWith("\\[");
    return { display, source: text.slice(2, -2).trim() };
  }

  async function start() {
    const root = document.querySelector("[data-md-component=content]") || document;
    const nodes = [...root.querySelectorAll(".arithmatex:not([data-typeset])")];
    if (!nodes.length) return;
    style();
    let katex;
    try {
      katex = await load();
    } catch {
      return; // Offline, or the CDN refused: the TeX stays as written.
    }
    for (const node of nodes) {
      const { display, source } = tex(node);
      katex.render(source, node, { displayMode: display, throwOnError: false, output: "htmlAndMathml" });
      node.dataset.typeset = "";
      if (!display && source.length <= 40) keepPunctuation(node);
    }
  }

  // A comma or full stop right after a short formula stays on its line. A long one is left free
  // to break inside, which matters more on a narrow screen.
  function keepPunctuation(node) {
    const next = node.nextSibling;
    const mark = next && next.nodeType === Node.TEXT_NODE && /^[.,;:)]+/.exec(next.data);
    if (!mark) return;
    const group = document.createElement("span");
    group.className = "sr-math-nowrap";
    node.before(group);
    group.append(node, mark[0]);
    next.data = next.data.slice(mark[0].length);
  }

  if (window.document$ && window.document$.subscribe) window.document$.subscribe(start);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
