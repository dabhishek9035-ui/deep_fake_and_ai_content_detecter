import {setupHumanizer} from "./humanizer.js";

const $ = (selector) => document.querySelector(selector);
const updateHumanizer = setupHumanizer(checkHealth);
const home = $("#home");
const dropzone = $("#dropzone");
const picker = $("#picker");
const editor = $("#doc-text");
const imageViews = $("#image-views");
const tabs = [$("#mode-image"), $("#mode-doc")];
const scans = [];
let active = null;
let current = null;
let status;
let mode = "image";

// Match the English word boundaries and extraction limit used by detector.text_extract.
const minWords = 30;
const maxChars = 500_000;
const sampleText = `When the library moved its seed exchange to the front desk, the packets disappeared in a week. By April, staff had given away three hundred envelopes of beans, marigolds and basil. Nobody knew how many seeds had actually sprouted.

This spring, each envelope comes with a postcard. Gardeners can draw a picture of the plant or jot down a few details about the soil and the date of the first harvest. In September, the librarians will pin the cards to a neighborhood map.`;

const sources = [
  ["Portrait", "portrait.png", "AI-generated", "50% 44%"],
  ["Landscape", "alpine.jpg", "Photo · Pexels", "50% 23%"],
  ["Cityscape", "city.png", "AI-generated", "50% 54%"],
  ["Wildlife", "tiger.jpg", "Photo · Pexels", "40% 35%"],
  ["Sunset", "sunset.jpg", "Photo · Pexels", "50% 73%"],
];
const labels = {
  LIKELY_AUTHENTIC: "Likely authentic",
  LIKELY_AI_OR_MANIPULATED: "Likely AI or manipulated",
  LIKELY_HUMAN: "Likely human",
  LIKELY_AI_GENERATED: "Likely AI-generated",
  INCONCLUSIVE_MANUAL_REVIEW: "Needs review",
};
const onDevice = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
if (!onDevice) {
  $("#privacy span").textContent = "This server discards inputs after processing. Recent scans stay in this tab.";
}
const isApple = /Mac|iPhone|iPad/.test(navigator.platform);
if (isApple) $("#modifier").textContent = "⌘";

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function arrow() {
  return $(".text-button[href='/docs'] .icon").cloneNode(true);
}

function addFact(list, label, value, className) {
  list.append(element("dt", label), element("dd", value, className));
}

function openDialog(selector) {
  $(selector).showModal();
}

for (const dialog of document.querySelectorAll("dialog")) {
  dialog.querySelector("[data-close]").onclick = () => dialog.close();
  dialog.addEventListener("click", (event) => {
    if (event.target !== dialog) return;
    const bounds = dialog.getBoundingClientRect();
    if (event.clientX < bounds.left || event.clientX > bounds.right ||
        event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close();
  });
}
$("#guide").onclick = $("#explain").onclick = () => {
  const writing = !$("#humanizer").hidden;
  $("#guide-image").hidden = writing || ($("#recent").hidden && mode === "text");
  $("#guide-text").hidden = writing || ($("#recent").hidden && mode === "image");
  $("#guide-humanizer").hidden = !writing;
  openDialog("#about");
};
$("#health").onclick = () => openDialog("#model-info");
$("#recheck").onclick = checkHealth;

function showAvailability() {
  const notice = $("#availability");
  let warning = "";
  if ($("#health").dataset.state === "offline") {
    warning = "Detector offline. Check the server and refresh the model status.";
  } else if (status) {
    if (mode === "text" && !status.text_model_loaded) {
      warning = "Text model unavailable. You can still extract text and inspect writing statistics.";
    } else if (mode === "image" && !status.models.length) {
      warning = "Image model unavailable. You can still inspect file details and image measurements.";
    }
  }
  notice.textContent = warning;
  notice.hidden = !warning;
}

async function checkHealth() {
  const indicator = $("#health");
  const panel = $("#models");
  if ($("#recheck").disabled) return;
  $("#recheck").disabled = true;
  try {
    const response = await fetch("/health", {cache: "no-store", signal: AbortSignal.timeout(8000)});
    if (!response.ok) throw new Error();
    status = await response.json();
    const count = status.models.length + Number(!!status.text_model_loaded) +
      Number(status.humanizer?.state === "ready");
    indicator.dataset.state = count ? "ready" : "missing";
    $("#health span").textContent = count ? `${count} model${count > 1 ? "s" : ""} online` : "No models";
    panel.replaceChildren();
    for (const model of [...status.models, status.text_model].filter(Boolean)) {
      const details = element("dl");
      addFact(details, "Bundle", model.file);
      addFact(details, "Architecture", model.architecture);
      if (model !== status.text_model) addFact(details, "Input", inputDescription(model));
      addFact(details, "Temperature", model.temperature.toFixed(4));
      if (model.offset != null) addFact(details, "Offset", model.offset.toFixed(4));
      addFact(details, "Selected epoch", model.epoch ?? "Unknown");
      addFact(details, "Training data ID", model.training_data_id, "hash");
      const title = model === status.text_model ? "Text detector" : `Image detector · ${model.name}`;
      panel.append(element("h3", title), details);
    }
    if (!status.models.length) panel.append(element("p", "Image model unavailable. Only metadata and pixel measurements are available."));
    if (!status.text_model_loaded) panel.append(element("p", "Text model unavailable. Only text extraction and writing statistics are available."));
    if (status.humanizer) {
      const details = element("dl");
      const h = status.humanizer;
      addFact(details, "Model", "Qwen3 4B · V2 adapter");
      addFact(details, "Status", h.message || ({
        installed: "Loads on first use", ready: "Online", loading: "Loading…",
      })[h.state] || "Unavailable");
      if (h.runtime) addFact(details, "Runtime", h.runtime);
      addFact(details, "Input", `${h.max_tokens} tokens`);
      panel.append(element("h3", "Text humanizer"), details);
    }
  } catch {
    status = null;
    indicator.dataset.state = "offline";
    $("#health span").textContent = "Offline";
    panel.replaceChildren(element("p", "Cannot reach the detector. Start the server and refresh its status."));
  } finally {
    $("#recheck").disabled = false;
    updateHumanizer(status);
    showAvailability();
  }
}

// A local model download can finish while the user is working on a draft.
function checkEditorSetup() {
  if (!document.hidden && location.hash === "#humanizer" &&
      (!status || ["unavailable", "loading"].includes(status.humanizer?.state))) {
    checkHealth();
  }
}
document.addEventListener("visibilitychange", checkEditorSetup);
setInterval(checkEditorSetup, 30000);

for (const [title, name, origin, position] of sources) {
  const button = element("button", null, "sample");
  const image = element("img");
  image.alt = "";
  image.src = `/assets/samples/${name}`;
  image.style.objectPosition = position;
  const titleBlock = element("span", title);
  titleBlock.append(element("small", origin));
  button.append(image, titleBlock, arrow());
  button.onclick = () => runScan({url: image.src, name, origin});
  $("#samples").append(button);
}
$("#reveal").onchange = (event) => $("#samples").classList.toggle("revealed", event.target.checked);

function setMode(next) {
  mode = next;
  const isText = mode === "text";
  const link = isText ? "#text" : "#analyze";
  for (const item of document.querySelectorAll(".brand, #nav-analyze, #new-scan, .empty .primary")) item.href = link;
  for (const tab of tabs) {
    const selected = tab.dataset.mode === next;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
  }
  $("#start-title").textContent = isText ? "AI text detector" : "AI image detector";
  $("#start-intro").textContent = isText
    ? "Check writing for signs of AI generation. Paste text or upload a document."
    : "Check an image for signs of AI generation or digital manipulation.";
  dropzone.hidden = isText;
  $("#doc-panel").hidden = !isText;
  $(".samples-head").hidden = isText;
  $("#samples").hidden = isText;
  $("#error").hidden = true;
  showAvailability();
}

function switchTab(next) {
  setMode(next);
  history.replaceState(null, "", $("#nav-analyze").hash);
}
for (const tab of tabs) {
  tab.onclick = () => switchTab(tab.dataset.mode);
  tab.onkeydown = (event) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const next = event.key === "Home" ? tabs[0] : event.key === "End" ? tabs[1] : tabs.find(item => item !== tab);
    switchTab(next.dataset.mode);
    next.focus();
  };
}

function draftText() {
  return editor.value.trim().replace(/\n{3,}/g, "\n\n");
}

function updateEditor() {
  const text = draftText();
  // Count Unicode code points as Python does, without copying the entire draft to an array.
  const chars = text.length - (text.match(/[\uD800-\uDBFF][\uDC00-\uDFFF]/g)?.length ?? 0);
  const tooLong = chars > maxChars;
  const words = tooLong ? 0 : text.match(/[A-Za-z0-9']+/g)?.length ?? 0;
  $("#doc-count").textContent = tooLong ? "Text too long" : wordCount(words);
  const hint = $("#doc-hint");
  if (tooLong) hint.textContent = "Shorten to 500,000 characters.";
  else if (!text) hint.textContent = `${minWords}+ words for a verdict`;
  else if (!words) hint.textContent = "No English words detected.";
  else if (words < minWords) hint.textContent = `Fewer than ${minWords} words. Review only.`;
  else if (text === sampleText) hint.textContent = "AI-written sample";
  else hint.textContent = `${chars.toLocaleString()} characters`;
  hint.classList.toggle("warning", tooLong || (!!text && words < minWords));
  $("#doc-clear").hidden = !editor.value;
  $("#doc-sample").hidden = !!editor.value;
  $("#doc-submit").disabled = !text || tooLong;
  $("#error").hidden = true;
}

editor.oninput = updateEditor;
editor.onkeydown = (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && !event.isComposing) {
    event.preventDefault();
    $("#doc-submit").click();
  }
};
$("#doc-submit").title = isApple ? "Analyze text (⌘ Enter)" : "Analyze text (Ctrl+Enter)";
$("#doc-sample").onclick = $("#doc-clear").onclick = (event) => {
  editor.value = event.currentTarget.id === "doc-sample" ? sampleText : "";
  updateEditor();
  editor.focus();
};
$("#doc-submit").onclick = () => {
  const text = draftText();
  if (text) runScan({text, name: "pasted.txt", origin: text === sampleText ? "AI-generated" : undefined});
};

function showSection(id, focus = true) {
  for (const section of document.querySelectorAll("main > section")) section.hidden = section.id !== id;
  const nav = id === "recent" ? "nav-history" : id === "humanizer" ? "nav-humanizer" : "nav-analyze";
  for (const link of document.querySelectorAll("nav a")) {
    if (link.id === nav) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  $("#error").hidden = true;
  if (focus) {
    window.scrollTo(0, 0);
    const input = mode === "text" ? editor : $("#browse");
    (id === "home" ? input : $(`#${id} h1`)).focus({preventScroll: true});
  }
}

function resetWork() {
  active?.abort();
  active = null;
  current = null;
  for (const dialog of document.querySelectorAll("dialog[open]")) dialog.close();
  $("#preview").removeAttribute("src");
  $("#enlarged img").removeAttribute("src");
  imageViews.replaceChildren();
  $("#metadata").replaceChildren();
  $("#doc-excerpt").replaceChildren();
  $("#chunk-list").replaceChildren();
  $("#show-excerpt").onclick = $("#show-chunks").onclick = null;
  $("#preview").alt = "";
  $("#enlarged img").alt = "";
  $("#error span").textContent = "";
  $("#caption").textContent = "";
  $("#working-on").textContent = "";
  $("#past").replaceChildren();
}

function route(focus = true) {
  resetWork();
  const hash = location.hash;
  if (hash === "#humanizer") {
    showSection("humanizer", focus);
    checkEditorSetup();
    return;
  }
  if (hash === "#history") {
    renderHistory();
    showSection("recent", focus);
    return;
  }
  const scan = scans.find(({result}) => hash === `#scan/${result.request_id}`);
  if (scan) {
    current = scan;
    setMode(scan.kind);
    // A refresh clears the report. Remember only which input to return to.
    history.replaceState({mode}, "", hash);
    renderReport(scan);
    showSection("report", focus);
    return;
  }
  if (hash === "#text" || hash === "#analyze") setMode(hash === "#text" ? "text" : "image");
  else switchTab(history.state?.mode === "text" ? "text" : "image");
  showSection("home", focus);
}
window.addEventListener("hashchange", () => route());
$("#cancel").onclick = () => route();
for (const link of [$(".brand"), $("#nav-analyze")]) {
  link.onclick = () => { if (active) route(); };
}

function showError(message) {
  $("#error span").textContent = message;
  $("#error").hidden = false;
  $("#error").scrollIntoView({block: "nearest"});
}
$("#dismiss").onclick = () => {
  $("#error").hidden = true;
  (mode === "text" ? editor : $("#browse")).focus();
};

function choose(files) {
  if (!files.length || active || home.hidden) return;
  if (files.length !== 1) return showError("Choose one file at a time.");
  const file = files[0];
  if (!file.size) return showError("This file is empty. Choose another file.");
  if (file.size > (status?.limits.bytes ?? 20_000_000)) return showError("Choose a file no larger than 20 MB.");
  const formats = status?.limits.text_formats ?? [".txt", ".pdf", ".docx", ".ppt", ".pptx"];
  if (formats.some(ext => file.name.toLowerCase().endsWith(ext))) switchTab("text");
  else if (/^image\/(jpeg|png|webp)$/.test(file.type) || /\.(jpe?g|png|webp)$/i.test(file.name)) switchTab("image");
  else if (mode === "text") return showError("Choose a PDF, DOCX, PPTX, PPT or TXT file.");
  runScan({file, name: file.name});
}

dropzone.onclick = () => picker.click();
$(".doc-upload").onclick = () => $("#doc-picker").click();
for (const input of [picker, $("#doc-picker")]) {
  input.onchange = () => {
    choose(input.files);
    input.value = "";
  };
}

function endDrag() {
  home.classList.remove("dragging");
}
window.addEventListener("dragover", (event) => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  if (!home.hidden && !$("dialog[open]")) home.classList.add("dragging");
});
window.addEventListener("drop", (event) => {
  endDrag();
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  if (!$("dialog[open]")) choose(event.dataTransfer.files);
});
window.addEventListener("dragleave", (event) => {
  if (!event.relatedTarget) endDrag();
});
window.addEventListener("paste", (event) => {
  if (home.hidden || $("dialog[open]")) return;
  const data = event.clipboardData;
  const text = data.getData("text/plain");
  if (event.target === editor && text) return; // Keep native paste, undo, and selection behavior.
  if (data.files.length) {
    event.preventDefault();
    choose(data.files);
  } else if (text) {
    event.preventDefault();
    switchTab("text");
    editor.focus();
    editor.setRangeText(text, editor.selectionStart, editor.selectionEnd, "end");
    updateEditor();
  } else showError("Copy text or a supported file to paste here.");
});

class ScanError extends Error {}

async function runScan({file, url, name, origin, text}) {
  if (active) return;
  const kind = mode;
  const isText = kind === "text";
  const request = new AbortController();
  active = request;
  const timeout = setTimeout(() => request.abort(), isText ? 120000 : 60000);
  $("#progress-title").textContent = isText ? "Analyzing text…" : "Analyzing image…";
  $("#working-on").textContent = text ? $("#doc-count").textContent : name;
  showSection("pending");
  try {
    if (url) {
      const sample = await fetch(url, {signal: request.signal});
      if (!sample.ok) throw new ScanError("This sample is unavailable. Try another image.");
      const blob = await sample.blob();
      file = new File([blob], name, {type: blob.type});
    }
    const body = new FormData();
    let size = file?.size;
    if (text) {
      // Multipart fields use CRLF and have a 1 MiB parser limit. Larger drafts use the TXT extractor.
      size = new Blob([text.replace(/\n/g, "\r\n")]).size;
      if (size > 1_048_576) {
        const draft = new File([text], name, {type: "text/plain"});
        body.set("file", draft);
        size = draft.size;
      } else body.set("text", text);
    } else body.set("file", file);
    const response = await fetch(isText ? "/analyze-text" : "/analyze", {method: "POST", body, signal: request.signal});
    if (!response.ok) {
      const detail = (await response.json().catch(() => ({}))).detail;
      if (isText && response.status === 404) throw new ScanError("Text analysis is unavailable. Restart the server with the updated API.");
      if (!isText && response.status === 415) throw new ScanError("Choose a still JPG, PNG or WebP image. This format could not be read.");
      if (!isText && response.status === 413) throw new ScanError("Choose a smaller image, up to 20 MB and 24 megapixels.");
      if (response.status < 500 && typeof detail === "string") throw new ScanError(detail);
      throw new ScanError("The server couldn’t complete the scan. Check model status and try again.");
    }
    const result = await response.json();
    if (request !== active) return;
    // Only create preview URLs for validated images, using the detected type.
    const preview = isText ? null : URL.createObjectURL(file.slice(0, file.size, result.file_context.mime_type));
    const title = text ? (origin ? "Sample text" : "Pasted text") : name;
    scans.unshift({kind, result, url: preview, name, title, origin, size, time: new Date()});
    if (scans.length > 10) {
      const oldest = scans.pop();
      if (oldest.url) URL.revokeObjectURL(oldest.url);
    }
    if (text) {
      editor.value = "";
      updateEditor();
    }
    location.hash = `scan/${result.request_id}`;
  } catch (error) {
    if (request !== active) return;
    const failure = request.signal.aborted ? "The scan took too long. Try a smaller input." :
      error instanceof ScanError ? error.message : "Couldn’t reach the detector. Check the server and try again.";
    showSection("home");
    showError(failure);
    checkHealth();
  } finally {
    clearTimeout(timeout);
    if (active === request) active = null;
  }
}

function renderHistory() {
  $("#clear").hidden = !scans.length;
  for (const {kind, result, title, url, time} of scans) {
    const entry = element("a", null, "history-entry");
    entry.href = `#scan/${result.request_id}`;
    entry.dataset.verdict = result.verdict;
    let thumb;
    if (kind === "text") {
      thumb = element("div", result.file_context?.format || "TXT", "history-badge");
    } else {
      thumb = element("img");
      thumb.src = url;
      thumb.alt = "";
    }
    const text = element("span");
    const subtitle = kind === "text" ? `${wordCount(result.file_context.word_count)} · ${time.toLocaleTimeString()}` : time.toLocaleTimeString();
    text.append(element("strong", title), element("small", subtitle));
    entry.append(thumb, text, element("b", labels[result.verdict] || result.verdict), arrow());
    $("#past").append(entry);
  }
}
$("#clear").onclick = () => openDialog("#confirm");
$("#remove").onclick = () => {
  for (const scan of scans) if (scan.url) URL.revokeObjectURL(scan.url);
  scans.length = 0;
  route();
};

function inputDescription(model) {
  const side = model.input_size ?? 224;
  if (model.input_mode === "dual") return `${side} × ${side} px global + native patch`;
  return `${side} × ${side} px ${model.input_mode === "full" ? "full image" : "center crop"}`;
}

function renderViews({result, url, name}) {
  const {model_input_2, noise_residual, ela} = result.visual_artifacts;
  const inputs = new Map();
  for (const model of result.model_results) {
    const key = model.input_artifact || "model_crop";
    const title = model_input_2 ? model.name : model.input_mode === "center" ? "Model crop" : "Model input";
    const caption = model.input_mode === "dual"
      ? `Global view · ${model.input_size} × ${model.input_size} px. The model also uses a native patch, which isn’t shown.`
      : `Scored input · ${inputDescription(model)}`;
    inputs.set(key, [title, result.visual_artifacts[key], caption]);
  }
  const [x, y, right, bottom] = result.file_context.measurement_box_xyxy;
  const region = `${right - x} × ${bottom - y} px center region`;
  const views = [
    ["Original", url, name],
    ...inputs.values(),
    ["Noise", noise_residual, `Pixel variation amplified 8× · ${region}.`],
    ["JPEG error", ela, `Difference after JPEG recompression, amplified 12× · ${region}.`],
  ];
  for (const [label, src, caption] of views) {
    if (!src) continue;
    const button = element("button", label);
    button.onclick = () => {
      for (const item of imageViews.children) item.setAttribute("aria-pressed", String(item === button));
      $("#preview").src = src;
      $("#preview").alt = `${label} view of ${name}`;
      $("#caption").textContent = caption;
    };
    imageViews.append(button);
  }
  imageViews.firstChild.click();
}
$(".viewport").onclick = () => {
  $("#enlarged img").src = $("#preview").src;
  $("#enlarged img").alt = $("#preview").alt;
  openDialog("#enlarged");
};

function wordCount(count) {
  return `${count.toLocaleString()} ${count === 1 ? "word" : "words"}`;
}

function formatSize(bytes) {
  if (bytes < 1000) return `${bytes} ${bytes === 1 ? "byte" : "bytes"}`;
  return bytes < 1e6 ? `${(bytes / 1000).toFixed(1)} KB` : `${(bytes / 1e6).toFixed(2)} MB`;
}

function reasonFor({verdict, model_results: models, file_context: file}, isText) {
  if (!models.length) {
    return isText
      ? "No text model is loaded. Only extracted text and writing statistics are available."
      : "No image model is loaded. Only file details and pixel measurements are available.";
  }
  if (isText && file.word_count < minWords) {
    return file.word_count
      ? `Verity counted ${wordCount(file.word_count)}. It needs at least ${minWords} words for a verdict, regardless of the score.`
      : "Verity could not identify any words using its English word counter. Disregard the score for this text.";
  }
  const subject = models.length > 1 ? "Both scores are" : "The score is";
  if (verdict === "LIKELY_AUTHENTIC" || verdict === "LIKELY_HUMAN") {
    return `${subject} below 30%. Check the original source before relying on this result.`;
  }
  if (verdict === "LIKELY_AI_OR_MANIPULATED" || verdict === "LIKELY_AI_GENERATED") {
    return `${subject} above 70%. Verify the source before treating this ${isText ? "text" : "image"} as AI-generated.`;
  }
  if (models.every((item) => item.verdict === verdict)) {
    return `${subject} in the 30–70% review range. Compare with a verified original.`;
  }
  return "The models did not reach the same conclusion. Check the source and compare with an original.";
}

function renderTextViews({result, title}) {
  const {chunks, text_preview: excerpt, file_context: file} = result;
  const excerptPanel = $("#doc-excerpt");
  const chunkList = $("#chunk-list");
  excerptPanel.textContent = excerpt;
  const partial = file.char_count > Array.from(excerpt).length;
  const scope = partial ? " · First 4,000 characters shown" : "";
  const previewCaption = `${title} · ${wordCount(file.word_count)}${scope}`;
  const coverage = [];
  if (file.truncated) coverage.push("Only the first 500,000 characters were extracted.");
  if (chunks.length && file.char_count > 50_000) coverage.push("The model sampled passages across the extracted text.");
  else if (chunks.length === 16) coverage.push("The model used the first 16 passages. Later text may be missing from the score.");
  $("#coverage").hidden = !coverage.length;
  $("#coverage").textContent = coverage.join(" ");

  for (const chunk of chunks) {
    const card = element("div", null, "chunk-row");
    const heading = element("p");
    const label = `Passage ${chunk.index} · ${chunk.token_count} tokens`;
    heading.append(element("span", label), element("b", `${(chunk.score * 100).toFixed(1)}%`));
    const snippet = element("div", chunk.preview + (chunk.preview.length >= 180 ? "…" : ""));
    snippet.dir = "auto";
    card.append(heading, snippet);
    chunkList.append(card);
  }
  const showExcerpt = $("#show-excerpt");
  const showChunks = $("#show-chunks");
  showChunks.hidden = !chunks.length;
  showChunks.textContent = `Passage scores (${chunks.length})`;
  function selectView(passages) {
    showExcerpt.setAttribute("aria-pressed", String(!passages));
    showChunks.setAttribute("aria-pressed", String(passages));
    chunkList.hidden = !passages;
    excerptPanel.hidden = passages;
    $("#caption").textContent = passages
      ? "Each excerpt shows the start of a scored passage. Passages may overlap."
      : previewCaption;
  }
  showExcerpt.onclick = () => selectView(false);
  showChunks.onclick = () => selectView(true);
  selectView(false);
  excerptPanel.scrollTop = chunkList.scrollTop = 0;
}

function renderReport(scan) {
  const {kind, name, size, origin, result} = scan;
  const isText = kind === "text";
  const {verdict, model_results, file_context: file, module_breakdown} = result;
  $("#result-title").textContent = isText ? "Text analysis" : "Image analysis";
  $(".preview").setAttribute("aria-label", isText ? "Text inspection" : "Image inspection");
  $(".viewport").hidden = isText;
  imageViews.hidden = isText;
  $("#doc-preview").hidden = !isText;
  $("#coverage").hidden = true;
  $("#details-title").textContent = isText ? "Text details" : "File details";
  $("#export").title = isText ? "Includes text excerpts and metadata" : "Includes image metadata";
  for (const details of document.querySelectorAll(".facts details")) details.open = true;
  if (isText) renderTextViews(scan);
  else renderViews(scan);

  $(".summary").dataset.verdict = verdict;
  $("#duration").textContent = `${Math.round(result.total_latency_ms)} ms`;
  $("#verdict").textContent = labels[verdict] || verdict;
  $("#reason").textContent = reasonFor(result, isText);
  if (origin === "AI-generated" && ["LIKELY_HUMAN", "LIKELY_AUTHENTIC"].includes(verdict)) {
    $("#reason").textContent = "The detector missed this AI-generated sample. Its score fell below the 30% cutoff.";
  } else if (origin?.startsWith("Photo") && verdict === "LIKELY_AI_OR_MANIPULATED") {
    $("#reason").textContent = "The score exceeded 70% for this sample photograph. Check the source and editing history.";
  }
  $("#source-note").textContent = origin ? `Sample source · ${origin}` : "";
  const scores = $("#scores");
  scores.replaceChildren();
  if (model_results.length) {
    scores.append(element("h3", isText ? "AI text score" : "AI or manipulation score"));
    for (const model of model_results) {
      const row = element("div", null, "score");
      row.dataset.verdict = model.verdict;
      const line = element("p", model.name);
      const percent = `${(model.score * 100).toFixed(1)}%`;
      line.append(element("b", percent));
      const track = element("div", null, "track");
      const fill = element("span");
      fill.style.width = percent;
      track.append(fill);
      row.append(line, track);
      scores.append(row);
    }
    const note = isText
      ? "This score reflects signs of AI generation. It cannot establish authorship or measure how much text AI wrote."
      : "Higher scores indicate stronger signs of AI generation or manipulation. Verify the source independently.";
    scores.append(element("p", note, "note"));
  }

  const fileDetails = $("#metadata");
  fileDetails.replaceChildren();
  const diagnostics = $("#diagnostics");
  diagnostics.replaceChildren();

  if (isText) {
    addFact(fileDetails, "Filename", name);
    addFact(fileDetails, "Format", file.format);
    addFact(fileDetails, "Size", formatSize(size));
    addFact(fileDetails, "Words", file.word_count.toLocaleString());
    addFact(fileDetails, "Sentences", file.sentence_count.toLocaleString());
    addFact(fileDetails, "Characters", file.char_count.toLocaleString());
    const unit = {PDF: "Pages", DOCX: "Paragraphs", PPTX: "Slides"}[file.format];
    if (unit) addFact(fileDetails, unit, file.page_or_slide_count);
    addFact(fileDetails, "SHA-256", result.document_hash, "hash");

    $("#diag-title").textContent = "Writing statistics";
    $("#diag-note").textContent = "These patterns describe the extracted text. Writing style alone cannot establish who wrote it.";
    const st = result.stylometrics;
    addFact(diagnostics, "Average word length", `${st.avg_word_length} characters`);
    addFact(diagnostics, "Average sentence length", `${st.avg_sentence_length} words`);
    addFact(diagnostics, "Sentence length (SD)", `${st.sentence_length_std} words`);
    addFact(diagnostics, "Lexical diversity (RTTR)", st.lexical_diversity_rttr);
    addFact(diagnostics, "Repeated word pairs", `${(st.bigram_repeat_ratio * 100).toFixed(2)}%`);
    addFact(diagnostics, "Punctuation density", `${(st.punctuation_density * 100).toFixed(2)}%`);
    return;
  }

  const modules = Object.fromEntries(module_breakdown.map((item) => [item.module_id, item]));
  addFact(fileDetails, "Filename", name);
  addFact(fileDetails, "File type", file.mime_type.split("/")[1].toUpperCase());
  addFact(fileDetails, "File size", formatSize(size));
  addFact(fileDetails, "Dimensions", `${file.oriented_resolution.join(" × ")} px`);
  addFact(fileDetails, "Color mode", file.color_mode);
  addFact(fileDetails, "EXIF", file.has_exif ? "Present" : "Not found");
  addFact(fileDetails, "XMP", file.has_xmp ? "Present" : "Not found");
  for (const finding of modules.metadata_parser.findings) {
    const index = finding.indexOf(": ");
    if (index > 0) addFact(fileDetails, finding.slice(0, index), finding.slice(index + 2));
  }
  addFact(fileDetails, "SHA-256", result.image_hash, "hash");
  $("#diag-title").textContent = "Forensic measurements";
  $("#diag-note").textContent = "These measurements describe the central region. Edges and compression can also produce bright areas. Only model scores affect the assessment.";
  const [x, y, right, bottom] = file.measurement_box_xyxy;
  addFact(diagnostics, "Region", `${right - x} × ${bottom - y} px`);
  const ela = modules.ela_engine.raw_score;
  const spectral = modules.spectral.raw_score;
  addFact(diagnostics, "Mean JPEG error", ela == null ? "JPEG only" : `${ela.toFixed(2)} / 255`);
  addFact(diagnostics, "Mean noise residual", `${modules.noise_residual.raw_score.toFixed(2)} / 255`);
  addFact(diagnostics, "High-frequency energy", spectral == null ? "No signal" : `${(spectral * 100).toFixed(2)}%`);
}

$("#export").onclick = () => {
  if (!current) return;
  const {visual_artifacts, ...report} = current.result;
  const data = {...report, filename: current.name, scanned_at: current.time, sample_source: current.origin};
  const download = element("a");
  download.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: "application/json"}));
  download.download = `verity-${(report.image_hash || report.document_hash || "scan").slice(0, 12)}.json`;
  download.click();
  setTimeout(() => URL.revokeObjectURL(download.href), 1000);
};

checkHealth();
route(false);
