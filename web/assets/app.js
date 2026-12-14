const $ = (selector) => document.querySelector(selector);
const home = $("#home");
const dropzone = $("#dropzone");
const picker = $("#picker");
const scans = [];
let active = null;
let current = null;
let status;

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
  INCONCLUSIVE_MANUAL_REVIEW: "Needs review",
};
const onDevice = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
if (!onDevice) {
  $("#privacy span").textContent = "This server processes your image and discards it after the scan.";
}
if (/Mac|iPhone|iPad/.test(navigator.platform)) $("#modifier").textContent = "⌘";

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
$("#guide").onclick = $("#explain").onclick = () => openDialog("#about");
$("#health").onclick = () => openDialog("#model-info");
$("#recheck").onclick = checkHealth;
async function checkHealth() {
  const indicator = $("#health");
  const panel = $("#models");
  $("#recheck").disabled = true;
  try {
    const response = await fetch("/health", {cache: "no-store", signal: AbortSignal.timeout(8000)});
    if (!response.ok) throw new Error();
    status = await response.json();
    const count = status.models.length;
    indicator.dataset.state = count ? "ready" : "missing";
    $("#health span").textContent = count ? `${count} model${count > 1 ? "s" : ""} online` : "No models";
    panel.replaceChildren();
    for (const model of status.models) {
      const details = element("dl");
      addFact(details, "Bundle", model.file);
      addFact(details, "Architecture", model.architecture);
      addFact(details, "Input", inputDescription(model));
      addFact(details, "Temperature", model.temperature.toFixed(4));
      addFact(details, "Selected epoch", model.epoch ?? "Unknown");
      addFact(details, "Training data ID", model.training_data_id, "hash");
      panel.append(element("h3", model.name), details);
    }
    if (count < 2) {
      panel.append(element("p", count ? "Only one model is loaded. Its score determines the result." :
        "No model bundles are loaded. You can still inspect metadata and pixel measurements."));
    }
  } catch {
    indicator.dataset.state = "offline";
    $("#health span").textContent = "Offline";
    panel.replaceChildren(element("p", "Cannot reach the detector. Start the local server and refresh its status."));
  } finally {
    $("#recheck").disabled = false;
  }
}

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

function showSection(id, focus = true) {
  for (const section of document.querySelectorAll("main > section")) section.hidden = section.id !== id;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.id === (id === "recent" ? "nav-history" : "nav-analyze")) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  $("#error").hidden = true;
  if (focus) {
    window.scrollTo(0, 0);
    (id === "home" ? $("#browse") : $(`#${id} h1`)).focus({preventScroll: true});
  }
}

function resetWork() {
  active?.abort();
  active = null;
  current = null;
  for (const dialog of document.querySelectorAll("dialog[open]")) dialog.close();
  $("#preview").removeAttribute("src");
  $("#enlarged img").removeAttribute("src");
  $(".views").replaceChildren();
  $("#metadata").replaceChildren();
  $("#caption").textContent = "";
  $("#working-on").textContent = "";
  $("#past").replaceChildren();
}

function route(focus = true) {
  resetWork();
  const hash = location.hash;
  if (hash === "#history") {
    renderHistory();
    showSection("recent", focus);
    return;
  }
  const scan = scans.find(({result}) => hash === `#scan/${result.request_id}`);
  if (scan) {
    current = scan;
    renderReport(scan);
    showSection("report", focus);
    return;
  }
  if (hash !== "#analyze") history.replaceState(null, "", "#analyze");
  showSection("home", focus);
}
window.addEventListener("hashchange", () => route());
$("#cancel").onclick = () => route();
function showError(message) {
  $("#error span").textContent = message;
  $("#error").hidden = false;
  dropzone.after($("#error"));
  $("#error").scrollIntoView({block: "nearest"});
}
$("#dismiss").onclick = () => {
  $("#error").hidden = true;
  $("#browse").focus();
};

function choose(files) {
  if (!files.length || active || home.hidden) return;
  if (files.length !== 1) return showError("Choose one image at a time.");
  const file = files[0];
  if (!file.size) return showError("This file is empty. Choose another image.");
  if (file.size > (status?.limits.bytes ?? 20_000_000)) return showError("Choose a file no larger than 20 MB.");
  runScan({file, name: file.name});
}
dropzone.onclick = () => picker.click();
picker.onchange = () => {
  choose(picker.files);
  picker.value = "";
};
for (const type of ["dragover", "drop"]) {
  window.addEventListener(type, (event) => {
    if (!event.dataTransfer.types.includes("Files")) return;
    event.preventDefault();
    if (home.hidden || $("dialog[open]")) return;
    if (type === "dragover") dropzone.classList.add("dragging");
    else {
      dropzone.classList.remove("dragging");
      choose(event.dataTransfer.files);
    }
  });
}
window.addEventListener("dragleave", (event) => {
  if (!event.relatedTarget) dropzone.classList.remove("dragging");
});
window.addEventListener("paste", (event) => {
  if (home.hidden || $("dialog[open]")) return;
  if (event.clipboardData.files.length) choose(event.clipboardData.files);
  else showError("Copy an image to paste here. Links and text can’t be scanned.");
});

class ScanError extends Error {}

async function runScan({file, url, name, origin}) {
  if (active) return;
  const request = new AbortController();
  active = request;
  const timeout = setTimeout(() => request.abort(), 60000);
  $("#working-on").textContent = name;
  showSection("pending");
  try {
    if (url) {
      const sample = await fetch(url, {signal: request.signal});
      if (!sample.ok) throw new ScanError("This sample is unavailable. Try another image.");
      const blob = await sample.blob();
      file = new File([blob], name, {type: blob.type});
    }
    const body = new FormData();
    body.set("file", file);
    const response = await fetch("/analyze", {method: "POST", body, signal: request.signal});
    if (!response.ok) {
      const detail = (await response.json().catch(() => ({}))).detail;
      if (response.status === 415) throw new ScanError("Choose a still JPG, PNG or WebP image. This format could not be read.");
      if (response.status === 413) throw new ScanError("Choose a smaller image, up to 20 MB and 24 megapixels.");
      if (response.status === 422 && typeof detail === "string") throw new ScanError(`${detail}. Choose another file.`);
      throw new ScanError("The server couldn’t complete the scan. Check model status and try again.");
    }
    const result = await response.json();
    if (request !== active) return;
    // Only preview validated images. Use the detected type even if the filename was misleading.
    const image = file.slice(0, file.size, result.file_context.mime_type);
    scans.unshift({result, url: URL.createObjectURL(image), name, origin, size: file.size, time: new Date()});
    if (scans.length > 10) URL.revokeObjectURL(scans.pop().url);
    location.hash = `scan/${result.request_id}`;
  } catch (error) {
    if (request !== active) return;
    const failure = request.signal.aborted ? "The scan took too long. Try again with a smaller image." :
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
  for (const {result, name, url, time} of scans) {
    const entry = element("a", null, "history-entry");
    entry.href = `#scan/${result.request_id}`;
    entry.dataset.verdict = result.verdict;
    const thumbnail = element("img");
    thumbnail.src = url;
    thumbnail.alt = "";
    const text = element("span");
    text.append(element("strong", name), element("small", time.toLocaleTimeString()));
    entry.append(thumbnail, text, element("b", labels[result.verdict]), arrow());
    $("#past").append(entry);
  }
}
$("#clear").onclick = () => openDialog("#confirm");
$("#remove").onclick = () => {
  for (const scan of scans) URL.revokeObjectURL(scan.url);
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
    const title = model_input_2 ? model.name : model.input_mode === "full" ? "Model input" : "Model crop";
    inputs.set(key, [title, result.visual_artifacts[key], `Scored input · ${inputDescription(model)}`]);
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
      for (const item of $(".views").children) item.setAttribute("aria-pressed", String(item === button));
      $("#preview").src = src;
      $("#preview").alt = `${label} view of ${name}`;
      $("#caption").textContent = caption;
    };
    $(".views").append(button);
  }
  $(".views").firstChild.click();
}
$(".viewport").onclick = () => {
  $("#enlarged img").src = $("#preview").src;
  $("#enlarged img").alt = $("#preview").alt;
  openDialog("#enlarged");
};

function reasonFor({verdict, model_results: models}) {
  if (!models.length) return "No model is loaded. Only file details and pixel measurements are available.";
  const subject = models.length > 1 ? "Both scores are" : "The score is";
  if (verdict === "LIKELY_AUTHENTIC") return `${subject} below 30%. Check the original source before relying on this result.`;
  if (verdict === "LIKELY_AI_OR_MANIPULATED") return `${subject} above 70%. Verify the source before treating this image as manipulated.`;
  if (models.every((item) => item.verdict === verdict)) {
    return `${subject} in the 30–70% review range. Compare with the original file or check where the image came from.`;
  }
  return "The models did not reach the same conclusion. Check the source and compare the image with an original.";
}

function renderReport(scan) {
  const {name, size, origin, result} = scan;
  const {verdict, model_results, file_context: file, module_breakdown} = result;
  renderViews(scan);
  $(".summary").dataset.verdict = verdict;
  $("#duration").textContent = `${Math.round(result.total_latency_ms)} ms`;
  $("#verdict").textContent = labels[verdict];
  $("#reason").textContent = reasonFor(result);
  $("#source-note").textContent = origin ? `Sample source · ${origin}` : "";
  const scores = $("#scores");
  scores.replaceChildren();
  if (model_results.length) {
    scores.append(element("h3", "AI or manipulation score"));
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
    scores.append(element("p", "Higher scores indicate more signs of AI generation or editing. Scores alone cannot establish authenticity.", "note"));
  }

  const modules = Object.fromEntries(module_breakdown.map((item) => [item.module_id, item]));
  const fileDetails = $("#metadata");
  fileDetails.replaceChildren();
  addFact(fileDetails, "Filename", name);
  addFact(fileDetails, "File type", file.mime_type.split("/")[1].toUpperCase());
  addFact(fileDetails, "File size", size < 1e6 ? `${(size / 1000).toFixed(1)} KB` : `${(size / 1e6).toFixed(2)} MB`);
  addFact(fileDetails, "Dimensions", `${file.oriented_resolution.join(" × ")} px`);
  addFact(fileDetails, "Color mode", file.color_mode);
  addFact(fileDetails, "EXIF", file.has_exif ? "Present" : "Not found");
  addFact(fileDetails, "XMP", file.has_xmp ? "Present" : "Not found");
  for (const finding of modules.metadata_parser.findings) {
    const index = finding.indexOf(": ");
    if (index > 0) addFact(fileDetails, finding.slice(0, index), finding.slice(index + 2));
  }
  addFact(fileDetails, "SHA-256", result.image_hash, "hash");
  const diagnostics = $("#diagnostics");
  diagnostics.replaceChildren();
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
  download.download = `verity-${report.image_hash.slice(0, 12)}.json`;
  download.click();
  setTimeout(() => URL.revokeObjectURL(download.href), 1000);
};

checkHealth();
route(false);
