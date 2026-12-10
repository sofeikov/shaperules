/* The live parts of the site: a Run control on every example, the playground and the
 * "Ask a rule" widget of the home page.
 *
 * shaperules is pure Python with no dependencies, so it runs in the browser. Nothing is
 * fetched until a reader asks for it: the first Run, or the first edit of the widget, loads
 * Pyodide from a CDN, unpacks assets/shaperules.zip (the source at the commit the site was
 * built from, put there by tools/docs_hooks.py) and imports javascripts/sr_live.py, which
 * does the work. Before that the widget shows answers the build computed with the same file.
 */
(() => {
  "use strict";
  // Material's instant navigation may evaluate this file again: set up once.
  if (window.__shaperulesLive) return;
  window.__shaperulesLive = true;

  const ROOT = new URL("../", document.currentScript.src);
  const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";

  const ICONS = {
    play: "M8 5.14v13.72a1 1 0 0 0 1.5.86l11-6.86a1 1 0 0 0 0-1.72l-11-6.86A1 1 0 0 0 8 5.14z",
  };

  /* Small helpers */

  function el(tag, attributes = {}, ...children) {
    const node = document.createElement(tag);
    for (const [name, value] of Object.entries(attributes)) {
      if (value === false || value == null) continue;
      if (name === "class") node.className = value;
      else if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
      else node.setAttribute(name, value === true ? "" : value);
    }
    node.append(...children.filter((child) => child != null && child !== false));
    return node;
  }

  function icon(name) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    svg.classList.add("sr-icon", `sr-icon--${name}`);
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", ICONS[name]);
    svg.append(path);
    return svg;
  }

  // The last line of an error: a Python traceback ends with what went wrong.
  const reason = (error) => String(error.message || error).trim().split("\n").pop();

  const escape = (text) => text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  // Output with the three answers in their colours.
  const coloured = (text) =>
    escape(text).replace(
      /\b(Known|Refused|Unknown)\(/g,
      (_, word) => `<span class="sr-out sr-out--${word.toLowerCase()}">${word}</span>(`,
    );

  // The statements of an example: the lines after >>> and their ... continuations.
  function statements(example) {
    const lines = [];
    let inside = false;
    for (const line of example.split("\n")) {
      if (line.startsWith(">>> ") || line === ">>>") {
        lines.push(line.slice(4));
        inside = true;
      } else if (inside && (line.startsWith("... ") || line === "...")) {
        lines.push(line.slice(4));
      } else {
        inside = false;
      }
    }
    return lines.join("\n");
  }

  /* Python, loaded once and only when asked for */

  let booting = null;
  let stage = "";
  const watchers = new Set();

  function tell(text) {
    stage = text;
    watchers.forEach((watcher) => watcher(text));
  }

  function load(src) {
    return new Promise((resolve, reject) => {
      const node = el("script", { src });
      node.onload = resolve;
      node.onerror = () => reject(new Error(`could not load ${src}`));
      document.head.append(node);
    });
  }

  async function fetched(path) {
    const response = await fetch(new URL(path, ROOT));
    if (!response.ok) throw new Error(`could not load ${path}: ${response.status}`);
    return response;
  }

  async function boot() {
    tell("Loading Python…");
    await load(`${PYODIDE}pyodide.js`);
    const py = await window.loadPyodide({ indexURL: PYODIDE });
    tell("Loading shaperules…");
    const [archive, source] = await Promise.all([
      fetched("assets/shaperules.zip").then((response) => response.arrayBuffer()),
      fetched("javascripts/sr_live.py").then((response) => response.text()),
    ]);
    const packages = py.runPython("import site; site.getsitepackages()[0]");
    py.unpackArchive(archive, "zip", { extractDir: packages });
    py.FS.writeFile(`${packages}/sr_live.py`, source);
    const live = py.pyimport("sr_live");
    const version = py.runPython("import platform; platform.python_version()");
    tell("");
    return { py, live, version };
  }

  function python() {
    if (!booting) {
      booting = boot().catch((error) => {
        booting = null;
        tell("");
        throw error;
      });
    }
    return booting;
  }

  // Run blocks in one namespace. NumPy, or anything else Pyodide has, is loaded only if imported.
  async function run(request) {
    const { py, live, version } = await python();
    const code = [...(request.prior || []), request.target]
      .map((block) => (block.code != null ? block.code : statements(block.doctest)))
      .join("\n");
    if (/^\s*(import|from)\s/m.test(code)) {
      if (/\bnumpy\b/.test(code)) tell("Loading NumPy…");
      try {
        await py.loadPackagesFromImports(code);
      } catch (error) {
        // Code that does not parse says so itself when it runs.
      }
      tell("");
    }
    return { ...JSON.parse(live.run(JSON.stringify(request))), version };
  }

  function transcript(result) {
    const code = el("code");
    for (const cell of result.cells) {
      for (const line of cell.lines) {
        code.append(el("span", { class: "sr-t-p" }, line.slice(0, 4)), el("span", { class: "sr-t-in" }, line.slice(4)), "\n");
      }
      if (cell.got) {
        const out = el("span", { class: cell.error ? "sr-t-out sr-t-out--error" : "sr-t-out" });
        out.innerHTML = coloured(cell.got);
        code.append(out);
      }
      if (cell.ok === false) {
        code.append(el("span", { class: "sr-t-want" }, `# the page says:\n${cell.want || "(nothing)\n"}`));
      }
    }
    if (!code.childNodes.length) code.append(el("span", { class: "sr-t-want" }, "# nothing was printed\n"));
    return code;
  }

  // Follow the loading stages in a node while a task runs.
  async function following(node, idle, task) {
    const watcher = (text) => {
      node.textContent = text || idle;
    };
    watchers.add(watcher);
    watcher(stage);
    try {
      return await task();
    } finally {
      watchers.delete(watcher);
    }
  }

  function tabKey(area) {
    // Tab indents. Escape lets the next Tab leave the editor.
    let released = false;
    area.addEventListener("focus", () => {
      released = false;
    });
    area.addEventListener("keydown", (event) => {
      if (event.key === "Escape") released = true;
      if (event.key !== "Tab" || released || event.shiftKey || event.metaKey || event.ctrlKey || event.altKey) return;
      event.preventDefault();
      area.setRangeText("    ", area.selectionStart, area.selectionEnd, "end");
      area.dispatchEvent(new Event("input"));
    });
  }

  /* A Run control on every example */

  function examples(root) {
    const codes = [...root.querySelectorAll(".md-typeset div.highlight > pre > code")].filter(
      (code) => /^>>> /m.test(code.textContent) && !code.dataset.srLive,
    );
    const blocks = codes.map((code) => ({ code, text: code.textContent, panel: null, edited: null }));
    blocks.forEach((block, at) => {
      block.code.dataset.srLive = "1";
      block.button = el(
        "button",
        {
          class: "sr-run",
          type: "button",
          title: "Run this example in your browser",
          onclick: () => runBlock(blocks, at),
        },
        icon("play"),
        el("span", {}, "Run"),
      );
      block.code.parentElement.append(block.button);
    });
  }

  function panelOf(blocks, at) {
    const block = blocks[at];
    if (block.panel) return block.panel;
    const status = el("span", { class: "sr-live__status" });
    const output = el("pre", { class: "sr-live__out" });
    const editor = el("textarea", {
      class: "sr-live__editor",
      spellcheck: "false",
      autocapitalize: "off",
      autocomplete: "off",
      "aria-label": "The example's code",
      hidden: true,
    });
    const again = el("button", { class: "sr-live__btn sr-live__btn--go", type: "button", hidden: true }, "Run");
    const edit = el("button", { class: "sr-live__btn", type: "button" }, "Edit");
    const reset = el("button", { class: "sr-live__btn", type: "button", hidden: true }, "Reset");
    const close = el("button", { class: "sr-live__btn", type: "button", "aria-label": "Close the live output" }, "Close");
    const node = el(
      "div",
      { class: "sr-live" },
      el("div", { class: "sr-live__bar" }, el("span", { class: "sr-live__dot" }), status, again, edit, reset, close),
      editor,
      output,
    );
    const fit = () => {
      editor.rows = Math.max(2, editor.value.split("\n").length);
    };
    editor.addEventListener("input", () => {
      block.edited = editor.value;
      fit();
    });
    editor.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
        event.preventDefault();
        runBlock(blocks, at);
      }
    });
    tabKey(editor);
    again.addEventListener("click", () => runBlock(blocks, at));
    edit.addEventListener("click", () => {
      block.edited = statements(block.text);
      editor.value = block.edited;
      fit();
      editor.hidden = again.hidden = reset.hidden = false;
      edit.hidden = true;
      editor.focus();
    });
    reset.addEventListener("click", () => {
      block.edited = null;
      editor.hidden = again.hidden = reset.hidden = true;
      edit.hidden = false;
      runBlock(blocks, at);
    });
    close.addEventListener("click", () => {
      node.remove();
      block.panel = null;
      block.edited = null;
      block.button.focus();
    });
    block.code.closest("div.highlight").after(node);
    block.panel = { node, status, output };
    return block.panel;
  }

  async function runBlock(blocks, at) {
    const block = blocks[at];
    const panel = panelOf(blocks, at);
    const asBlock = (other) => (other.edited != null ? { code: other.edited } : { doctest: other.text });
    panel.node.dataset.state = "busy";
    block.button.disabled = true;
    try {
      const result = await following(panel.status, "Running…", () =>
        run({ prior: blocks.slice(0, at).map(asBlock), target: asBlock(block) }),
      );
      const where = `Python ${result.version} in your browser`;
      if (block.edited != null) {
        panel.node.dataset.state = "edited";
        panel.status.textContent = `Your edit, run on ${where}`;
      } else if (result.ok === false) {
        panel.node.dataset.state = "differs";
        panel.status.textContent = `Run on ${where}: the output differs from the page`;
      } else {
        panel.node.dataset.state = "same";
        panel.status.textContent = `Run on ${where}: the same output as the page`;
      }
      panel.output.replaceChildren(transcript(result));
    } catch (error) {
      panel.node.dataset.state = "failed";
      panel.status.textContent = `Python did not load: ${reason(error)}`;
    } finally {
      block.button.disabled = false;
    }
  }

  /* The playground */

  const encode = (text) => btoa(String.fromCharCode(...new TextEncoder().encode(text))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  const decode = (text) =>
    new TextDecoder().decode(Uint8Array.from(atob(text.replace(/-/g, "+").replace(/_/g, "/")), (char) => char.charCodeAt(0)));

  function playground(root) {
    const host = root.querySelector("#sr-play");
    if (!host || host.dataset.ready) return;
    host.dataset.ready = "1";
    // The examples of the page, each a tested example with a title, are the presets.
    const presets = [...root.querySelectorAll(".md-typeset div.highlight")]
      .map((block) => ({ title: block.querySelector(".filename"), code: block.querySelector("pre > code") }))
      .filter((preset) => preset.title && preset.code && /^>>> /m.test(preset.code.textContent))
      .map((preset) => ({ title: preset.title.textContent, code: statements(preset.code.textContent) }));

    const editor = el("textarea", {
      class: "sr-play__editor",
      spellcheck: "false",
      autocapitalize: "off",
      autocomplete: "off",
      "aria-label": "Python to run",
    });
    const output = el("pre", { class: "sr-play__out", "aria-live": "polite" });
    const status = el("span", { class: "sr-play__status" });
    const engine = el("span", { class: "sr-window__engine" }, "nothing loaded yet");
    const go = el("button", { class: "md-button md-button--primary sr-play__go", type: "button" }, icon("play"), "Run");
    const share = el("button", { class: "md-button sr-play__share", type: "button" }, "Copy link");
    const chips = presets.map((preset) =>
      el("button", { class: "sr-chip", type: "button", onclick: () => choose(preset) }, preset.title),
    );
    const idle = () => {
      output.replaceChildren(
        el("code", {}, el("span", { class: "sr-t-want" }, "# Press Run. Python loads the first time, and then every run is quick.\n")),
      );
    };
    const mark = () => chips.forEach((chip, at) => chip.classList.toggle("sr-chip--on", presets[at].code === editor.value));
    function choose(preset) {
      editor.value = preset.code;
      mark();
      idle();
      status.textContent = "";
    }
    async function start() {
      go.disabled = true;
      host.dataset.state = "busy";
      try {
        const result = await following(status, "Running…", () => run({ target: { code: editor.value } }));
        output.replaceChildren(transcript(result));
        status.textContent = `Ran in ${Math.max(1, Math.round(result.seconds * 1000))} ms`;
        engine.textContent = `Python ${result.version} in your browser`;
        host.dataset.state = "ran";
      } catch (error) {
        status.textContent = `Python did not load: ${reason(error)}`;
        host.dataset.state = "failed";
      } finally {
        go.disabled = false;
      }
    }
    go.addEventListener("click", start);
    share.addEventListener("click", async () => {
      const link = new URL(location.href);
      link.hash = `code=${encode(editor.value)}`;
      try {
        await navigator.clipboard.writeText(link.href);
        status.textContent = "Link copied: it holds this code";
      } catch (error) {
        history.replaceState(null, "", link.href);
        status.textContent = "The address bar now holds a link to this code";
      }
    });
    editor.addEventListener("input", mark);
    editor.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
        event.preventDefault();
        start();
      }
    });
    tabKey(editor);

    host.replaceChildren(
      el(
        "div",
        { class: "sr-window" },
        el(
          "div",
          { class: "sr-window__bar" },
          el("span", { class: "sr-window__dots" }, el("i"), el("i"), el("i")),
          el("span", { class: "sr-window__title" }, "playground"),
          engine,
        ),
        el("div", { class: "sr-chips", role: "group", "aria-label": "Examples to start from" }, ...chips),
        el("div", { class: "sr-play__panes" }, editor, output),
        el(
          "div",
          { class: "sr-play__actions" },
          go,
          el("span", { class: "sr-play__hint" }, /Mac|iPhone|iPad/.test(navigator.platform) ? "⌘ Enter" : "Ctrl Enter"),
          status,
          share,
        ),
      ),
    );
    let given = null;
    const hash = /^#code=(.+)$/.exec(location.hash);
    if (hash) {
      try {
        given = decode(hash[1]);
      } catch (error) {
        given = null;
      }
    }
    if (given != null) {
      editor.value = given;
      mark();
      idle();
    } else if (presets.length) {
      choose(presets[0]);
    }
  }

  /* Ask a rule */

  const KINDS = { known: "Known", refused: "Refused", unknown: "Unknown", error: "Not asked" };

  function card(answer) {
    const pill = (kind) => el("span", { class: `sr-pill sr-${kind}` }, KINDS[kind]);
    const body = [];
    if (answer.kind === "known") {
      body.push(el("code", { class: "sr-card__value" }, answer.value));
    } else if (answer.kind === "refused") {
      body.push(el("code", { class: "sr-card__value" }, `raises ${answer.raises}`));
      body.push(el("p", { class: "sr-card__note" }, answer.message));
      body.push(el("p", { class: "sr-card__fine" }, "refusal ", el("code", {}, answer.refusal)));
    } else if (answer.kind === "unknown") {
      if (answer.likely && answer.likely.kind === "known") {
        body.push(el("code", { class: "sr-card__value sr-card__value--likely" }, answer.likely.value));
        body.push(el("p", { class: "sr-card__fine" }, "the likely reading, not a proof"));
      } else if (answer.likely && answer.likely.kind === "refused") {
        body.push(el("code", { class: "sr-card__value sr-card__value--likely" }, `raises ${answer.likely.raises}`));
        body.push(el("p", { class: "sr-card__fine" }, "the likely reading, not a proof"));
      }
      body.push(el("p", { class: "sr-card__note" }, answer.reason));
      if (answer.guard) body.push(el("p", { class: "sr-card__fine" }, "valid when ", el("code", {}, answer.guard)));
    } else {
      body.push(el("p", { class: "sr-card__note" }, answer.message));
    }
    if (answer.repairs && answer.repairs.length) {
      body.push(
        el(
          "div",
          { class: "sr-card__repairs" },
          el("p", { class: "sr-card__fine" }, "repairs, each proven:"),
          el(
            "ul",
            {},
            ...answer.repairs.map((repair) => el("li", {}, el("code", {}, repair.result), ` ${repair.edit}`)),
          ),
        ),
      );
    }
    return el(
      "div",
      { class: `sr-card sr-card--${answer.kind}`, title: answer.written },
      el("div", { class: "sr-card__head" }, el("span", { class: "sr-card__lib" }, answer.library), pill(answer.kind)),
      ...body,
    );
  }

  function ask(root) {
    const host = root.querySelector("#sr-ask");
    const data = root.querySelector("#sr-ask-data");
    if (!host || !data || host.dataset.ready) return;
    host.dataset.ready = "1";
    const { rules, presets, answers } = JSON.parse(data.textContent);
    const ruleOf = (name) => rules.find((rule) => rule.name === name);
    // One spelling for a question, so that what the build answered is found again.
    const settled = (asked) => {
      const rule = ruleOf(asked.rule);
      const values = {};
      for (const field of rule.fields) values[field.name] = String((asked.values || {})[field.name] ?? "").trim();
      return { rule: rule.name, values, facts: rule.facts ? String(asked.facts || "").trim() : "" };
    };
    const key = (asked) => JSON.stringify(settled(asked));
    const cache = new Map(answers.map(({ asked, answer }) => [key(asked), answer]));
    const defaults = (rule) => ({
      rule: rule.name,
      values: Object.fromEntries(rule.fields.map((field) => [field.name, field.default])),
      facts: "",
    });

    let asked = settled(presets[0]);
    let ticket = 0;
    let timer = 0;

    const form = el("div", { class: "sr-ask__form" });
    const call = el("code");
    const cards = el("div", { class: "sr-ask__cards", "aria-live": "polite" });
    const verdict = el("p", { class: "sr-ask__verdict" });
    const engine = el("span", { class: "sr-window__engine" }, "answers from the build");
    const chips = presets.map((preset) =>
      el(
        "button",
        {
          class: "sr-chip",
          type: "button",
          onclick: () => {
            asked = settled(preset);
            fields();
            answer();
          },
        },
        preset.label,
      ),
    );

    function changed(name, value, now) {
      if (name === "facts") asked.facts = value;
      else asked.values[name] = value;
      clearTimeout(timer);
      timer = setTimeout(answer, now ? 0 : 250);
    }

    function fields() {
      const rule = ruleOf(asked.rule);
      const select = el(
        "select",
        {
          onchange: (event) => {
            asked = settled(defaults(ruleOf(event.target.value)));
            fields();
            answer();
          },
        },
        ...rules.map((each) => el("option", { value: each.name, selected: each.name === rule.name }, each.name)),
      );
      const inputs = rule.fields.map((field) => {
        const value = asked.values[field.name];
        let input;
        if (field.kind === "choice") {
          input = el(
            "select",
            { onchange: (event) => changed(field.name, event.target.value, true) },
            ...field.choices.map((choice) => el("option", { value: choice, selected: choice === value }, choice)),
          );
        } else if (field.kind === "bool") {
          input = el("input", {
            type: "checkbox",
            checked: value === "true",
            onchange: (event) => changed(field.name, event.target.checked ? "true" : "", true),
          });
        } else {
          input = el("input", {
            type: "text",
            value,
            spellcheck: "false",
            autocapitalize: "off",
            autocomplete: "off",
            placeholder: field.placeholder || (field.optional ? "none" : ""),
            oninput: (event) => changed(field.name, event.target.value),
          });
        }
        const kind = { shape: "shape", dims: "shape", key: "key", axis: "axis", dtype: "type" }[field.kind] || "";
        return el(
          "label",
          { class: `sr-field sr-field--${field.kind}` },
          el("span", { class: "sr-field__name" }, field.label, kind && el("i", {}, kind)),
          input,
        );
      });
      if (rule.facts) {
        inputs.push(
          el(
            "label",
            { class: "sr-field sr-field--facts" },
            el("span", { class: "sr-field__name" }, "facts", el("i", {}, "optional")),
            el("input", {
              type: "text",
              value: asked.facts,
              spellcheck: "false",
              autocapitalize: "off",
              autocomplete: "off",
              placeholder: "batch >= 1, n <= 64",
              oninput: (event) => changed("facts", event.target.value),
            }),
          ),
        );
      }
      form.replaceChildren(
        el(
          "label",
          { class: "sr-field sr-field--rule" },
          el("span", { class: "sr-field__name" }, "rule", el("i", {}, rule.numpy)),
          select,
        ),
        ...inputs,
      );
    }

    function show(result) {
      const current = key(asked);
      chips.forEach((chip, at) => chip.classList.toggle("sr-chip--on", key(presets[at]) === current));
      host.dataset.state = "shown";
      if (result.error) {
        cards.replaceChildren(el("p", { class: "sr-ask__error" }, result.error));
        verdict.textContent = "";
        return;
      }
      call.textContent = result.call;
      cards.replaceChildren(...result.answers.map(card));
      const same = new Set(result.answers.map(({ library, written, ...rest }) => JSON.stringify(rest))).size === 1;
      verdict.textContent = same ? "The three libraries agree." : "The libraries differ here.";
      verdict.dataset.same = same;
    }

    async function answer() {
      const mine = ++ticket;
      const request = key(asked);
      if (cache.has(request)) return show(cache.get(request));
      host.dataset.state = "busy";
      try {
        const { live, version } = await following(engine, "asking…", python);
        cache.set(request, JSON.parse(live.ask(request)));
        engine.textContent = `live: Python ${version} in your browser`;
        if (mine === ticket) show(cache.get(request));
      } catch (error) {
        engine.textContent = "answers from the build";
        if (mine === ticket) show({ error: `Python did not load: ${reason(error)}` });
      }
    }

    host.replaceChildren(
      el(
        "div",
        { class: "sr-window" },
        el(
          "div",
          { class: "sr-window__bar" },
          el("span", { class: "sr-window__dots" }, el("i"), el("i"), el("i")),
          el("span", { class: "sr-window__title" }, "Ask a rule"),
          engine,
        ),
        el("div", { class: "sr-chips", role: "group", "aria-label": "Questions to start from" }, ...chips),
        form,
        el("pre", { class: "sr-ask__call" }, el("span", { class: "sr-t-p" }, ">>> "), call),
        cards,
        verdict,
      ),
    );
    fields();
    answer();
  }

  function start() {
    const root = document.querySelector("[data-md-component=content]") || document;
    ask(root);
    playground(root);
    examples(root);
  }

  if (window.document$ && window.document$.subscribe) window.document$.subscribe(start);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
