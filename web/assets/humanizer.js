const get = name => document.querySelector("#rewrite-" + name);
const words = text => (text.match(/\S+/g) || []).length;
const count = text => words(text) + (words(text) === 1 ? " word" : " words");
const sample = "Due to the fact that the weather was bad, we made the decision to postpone our hike until Friday.\n\nAt this point in time, we have received 12 replies. Please let me know if you can join us.";

// Find an ordered set of matching words. Render only text nodes, even for pasted HTML.
function highlight(original, suggestion) {
  const a = original.split(/\s+/);
  const b = suggestion.split(/\s+/);
  const lengths = Array.from({length: a.length + 1}, () => new Uint16Array(b.length + 1));
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      lengths[i][j] = a[i] === b[j] ? 1 + lengths[i + 1][j + 1]
        : Math.max(lengths[i + 1][j], lengths[i][j + 1]);
    }
  }
  const matches = new Set();
  let i = 0, j = 0;
  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) { matches.add(j); i++; j++; }
    else if (lengths[i + 1][j] >= lengths[i][j + 1]) i++;
    else j++;
  }
  const fragment = document.createDocumentFragment();
  let index = 0;
  for (const part of suggestion.split(/(\s+)/)) {
    if (!part) continue;
    if (/^\s/.test(part) || matches.has(index++)) fragment.append(part);
    else {
      const mark = document.createElement("mark");
      mark.textContent = part;
      fragment.append(mark);
    }
  }
  return fragment;
}

export function setupHumanizer(onFinish) {
  const input = get("source");
  const submit = get("submit");
  const result = get("result");
  const message = get("message");
  const copy = get("copy");
  let health, running = false, responseText = "", copyTimer;

  function notice(text = "", warning = false) {
    message.textContent = text;
    message.classList.toggle("warning", warning);
  }

  function controls() {
    const tooLong = input.value.length > (health?.max_chars ?? 6000);
    submit.disabled = running || !input.value.trim() || tooLong || !health || health.state === "unavailable";
    submit.title = "Humanize (" + (/Mac|iPhone|iPad/.test(navigator.platform) ? "⌘" : "Ctrl+") + "Enter)";
    input.readOnly = running;
    get("clear").disabled = running;
    get("clear").hidden = !input.value;
    get("sample").hidden = !!input.value;
    get("count").textContent = count(input.value);
    get("limit").textContent = tooLong ? "Shorten this passage" : "Up to 650 tokens";
    get("limit").classList.toggle("warning", tooLong);
    get("busy").hidden = !running;
    get("body").setAttribute("aria-busy", String(running));
    get("empty").hidden = running || !!responseText;
    result.hidden = !responseText;
    get("output-count").textContent = responseText ? count(responseText) : "Verity V2";
    get("toggle").hidden = !responseText || responseText === input.value.trim();
    copy.disabled = get("download").disabled = !responseText;
  }

  function render() {
    result.replaceChildren(get("highlight").checked && responseText
      ? highlight(input.value.trim(), responseText) : responseText);
  }

  function clearOutput() {
    clearTimeout(copyTimer);
    copy.querySelector("span").textContent = "Copy text";
    responseText = "";
    result.replaceChildren();
    notice();
    controls();
  }

  input.oninput = clearOutput;
  input.onkeydown = event => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && !event.isComposing) {
      event.preventDefault();
      submit.click();
    }
  };
  get("sample").onclick = get("clear").onclick = event => {
    input.value = event.currentTarget === get("sample") ? sample : "";
    clearOutput();
    input.focus();
  };
  get("highlight").onchange = render;

  submit.onclick = async () => {
    if (running || !input.value.trim()) return;
    running = true;
    clearOutput();
    const label = health?.state === "ready" ? "Rewriting your passage…" : "Loading V2 and rewriting your passage…";
    get("busy").querySelector("span").textContent = label;
    notice("You can switch tabs while the rewrite runs.");
    try {
      const response = await fetch("/humanize", {
        method: "POST", body: new URLSearchParams({text: input.value.trim()}),
        signal: AbortSignal.timeout(300000),
      });
      const data = await response.json();
      if (!response.ok) {
        notice(typeof data.detail === "string" ? data.detail : "Couldn’t rewrite this passage. Check model status.", true);
        return;
      }
      responseText = data.text;
      render();
      if (data.warnings.length) {
        notice("Kept original wording where these checks failed — " + data.warnings.join(", ") + ".", true);
      } else if (!data.changed) {
        notice("No changes suggested. The rewrite matches your original.");
      } else {
        notice("Rewrite ready in " + (data.total_latency_ms / 1000).toFixed(1) + " s.");
      }
      if (matchMedia("(max-width: 820px)").matches && location.hash === "#humanizer") {
        requestAnimationFrame(() => get("body").scrollIntoView({block: "nearest"}));
      }
    } catch (e) {
      notice(e.name === "TimeoutError" ? "The rewrite took too long. Try a shorter passage."
        : "Couldn’t reach the editor. Check model status and try again.", true);
    } finally {
      running = false;
      controls();
      onFinish();
    }
  };

  copy.onclick = async () => {
    const text = responseText;
    try {
      await navigator.clipboard.writeText(text);
      if (text !== responseText) return;
      copy.querySelector("span").textContent = "Copied";
      clearTimeout(copyTimer);
      copyTimer = setTimeout(() => { copy.querySelector("span").textContent = "Copy text"; }, 2000);
    } catch {
      const range = document.createRange();
      range.selectNodeContents(result);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      notice("Text selected. Use your device’s Copy command.", true);
    }
  };
  get("download").onclick = () => {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([responseText], {type: "text/plain;charset=utf-8"}));
    link.download = "verity-rewrite.txt";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  controls();
  return status => {
    health = status?.humanizer;
    const error = !status ? "Server offline. Refresh model status to reconnect."
      : !health ? "Restart Verity with the updated humanizer API." : health.message;
    get("availability").textContent = error || "";
    get("availability").hidden = !error;
    controls();
  };
}
