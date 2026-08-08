const DIMENSIONS = [
  {
    key: "intent_preservation",
    label: "Intent Preservation",
    question:
      "To what extent does this candidate preserve the source meme’s core meaning, stance, emotional tone, and humorous effect?",
    tooltip: "Whether the candidate keeps the source meme's meaning, stance, emotional tone, and humor.",
  },
  {
    key: "cultural_adaptation",
    label: "Cultural Adaptation",
    question:
      "How natural, appropriate, and relatable is this candidate for the target-culture audience?",
    tooltip: "Whether the candidate feels natural and culturally appropriate for the target audience.",
  },
  {
    key: "multimodal_coherence",
    label: "Multimodal Coherence",
    question:
      "How well do the image and text work together to convey a coherent joke, emotion, or message?",
    tooltip: "Whether image and text reinforce the same joke, emotion, or message.",
  },
  {
    key: "expression_quality",
    label: "Expression Quality",
    question:
      "How well-formed is the meme overall, including readable/appropriate text and visually usable image presentation?",
    tooltip: "Whether the meme is readable, clear, and visually usable overall.",
  },
];

const state = {
  annotatorId: "",
  config: null,
  currentQueue: "ch_to_us",
  currentIndex: 0,
  currentQueueTotal: 0,
  currentSample: null,
  form: { scores: {}, ranking: [] },
  activeTarget: null,
  saveTimer: null,
  guidelineExpanded: false,
};

const els = {
  gate: document.getElementById("annotatorGate"),
  annotatorForm: document.getElementById("annotatorForm"),
  annotatorId: document.getElementById("annotatorId"),
  app: document.getElementById("app"),
  pageTitle: document.getElementById("pageTitle"),
  queueSummary: document.getElementById("queueSummary"),
  progressText: document.getElementById("progressText"),
  directionText: document.getElementById("directionText"),
  annotatorText: document.getElementById("annotatorText"),
  sampleIndexText: document.getElementById("sampleIndexText"),
  sourceImage: document.getElementById("sourceImage"),
  sourceImageButton: document.getElementById("sourceImageButton"),
  sourceTranscriptionWrap: document.getElementById("sourceTranscriptionWrap"),
  sourceTranscription: document.getElementById("sourceTranscription"),
  cultureWrap: document.getElementById("cultureWrap"),
  cultureText: document.getElementById("cultureText"),
  candidateGrid: document.getElementById("candidateGrid"),
  queueSwitch: document.getElementById("queueSwitch"),
  rankingSlots: document.getElementById("rankingSlots"),
  rankingPreview: document.getElementById("rankingPreview"),
  rankingResetButton: document.getElementById("rankingResetButton"),
  previousButton: document.getElementById("previousButton"),
  nextButton: document.getElementById("nextButton"),
  saveStatus: document.getElementById("saveStatus"),
  guidelineToggle: document.getElementById("guidelineToggle"),
  guidelineCompact: document.getElementById("guidelineCompact"),
  guidelineExpanded: document.getElementById("guidelineExpanded"),
  modal: document.getElementById("imageModal"),
  modalImage: document.getElementById("modalImage"),
  modalClose: document.getElementById("modalClose"),
  candidateTemplate: document.getElementById("candidateTemplate"),
  scoreGroupTemplate: document.getElementById("scoreGroupTemplate"),
};

function safeJsonParse(text, fallback) {
  try {
    return JSON.parse(text);
  } catch {
    return fallback;
  }
}

function localDraftKey(sampleId) {
  return `meme-annotation-draft:${state.annotatorId}:${state.currentQueue}:${sampleId}`;
}

function localCurrentKey() {
  return "meme-annotation-current-annotator";
}

async function apiGet(url) {
  const response = await fetch(url);
  const payload = await response.json();
  if (!response.ok || !payload.ok) {
    throw new Error(payload.error || "Request failed");
  }
  return payload;
}

async function apiPost(url, body) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const payload = await response.json();
  if (!response.ok || !payload.ok) {
    throw new Error(payload.error || "Request failed");
  }
  return payload;
}

function emptyForm() {
  const scores = {};
  ["A", "B", "C", "D"].forEach((label) => {
    scores[label] = {};
  });
  return { scores, ranking: [] };
}

function mergeExisting(existing) {
  const form = emptyForm();
  if (!existing) return form;
  if (Array.isArray(existing.ranking) && existing.ranking.length === 4) {
    form.ranking = existing.ranking.slice();
  }
  Object.entries(existing.scores || {}).forEach(([label, dims]) => {
    form.scores[label] = { ...dims };
  });
  return form;
}

function saveLocalDraft() {
  if (!state.currentSample) return;
  localStorage.setItem(localDraftKey(state.currentSample.sample_id), JSON.stringify(state.form));
}

function restoreLocalDraft(sampleId) {
  return safeJsonParse(localStorage.getItem(localDraftKey(sampleId)), null);
}

function setSaveStatus(text, isError = false) {
  els.saveStatus.textContent = text;
  els.saveStatus.style.color = isError ? "#8d2f2f" : "";
}

function updateProgressText(progress) {
  const completed = progress.submitted_count || 0;
  const total = progress.total_samples || 0;
  els.progressText.textContent = `${completed} / ${total}`;
}

function renderQueueSummary(config) {
  els.queueSummary.innerHTML = "";
  (config.queues || []).forEach((queue) => {
    const card = document.createElement("div");
    card.className = "queue-pill";
    const label = document.createElement("strong");
    label.textContent = queue.label;
    const progress = document.createElement("span");
    progress.textContent = `${queue.submitted_count} / ${queue.total_samples} submitted`;
    card.append(label, progress);
    els.queueSummary.appendChild(card);
  });
}

function renderQueueSwitch(config) {
  els.queueSwitch.innerHTML = "";
  (config.queues || []).forEach((queue) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = `${queue.label} ${queue.submitted_count}/${queue.total_samples}`;
    button.classList.toggle("selected", queue.name === state.currentQueue);
    button.addEventListener("click", async () => {
      if (queue.name === state.currentQueue) return;
      await switchQueue(queue.name);
    });
    els.queueSwitch.appendChild(button);
  });
}

async function loadConfig() {
  const payload = await apiGet(`/api/config?annotator_id=${encodeURIComponent(state.annotatorId)}`);
  state.config = payload.config;
  if (!payload.config.queue_order.includes(state.currentQueue)) {
    state.currentQueue = payload.config.queue_order[0];
  }
  els.pageTitle.textContent = payload.config.title;
  els.annotatorText.textContent = state.annotatorId;
  updateProgressText(payload.config);
  renderQueueSummary(payload.config);
  renderQueueSwitch(payload.config);
}

async function loadSample(index) {
  setSaveStatus("Loading sample...");
  const payload = await apiGet(
    `/api/sample?annotator_id=${encodeURIComponent(state.annotatorId)}&queue=${encodeURIComponent(
      state.currentQueue
    )}&index=${encodeURIComponent(index)}`
  );
  state.currentIndex = payload.data.index;
  state.currentQueueTotal = payload.data.total;
  state.currentSample = payload.data.sample;
  const localDraft = restoreLocalDraft(state.currentSample.sample_id);
  state.form = mergeExisting(localDraft || payload.data.existing);
  renderSample(payload.data);
  setSaveStatus("Draft restored");
}

function renderSample(data) {
  const sample = data.sample;
  els.directionText.textContent = sample.direction || "-";
  els.sampleIndexText.textContent = `Sample ${data.display_index} / ${data.total}`;
  els.sourceImage.src = sample.source.image_url;
  els.sourceImageButton.onclick = () => openModal(sample.source.image_url);

  const sourceTranscription = (sample.source.transcription || "").trim();
  els.sourceTranscriptionWrap.classList.toggle("hidden", !sourceTranscription);
  els.sourceTranscription.textContent = sourceTranscription;

  const cultureText = [sample.source.source_culture, sample.source.target_culture].filter(Boolean).join(" -> ");
  els.cultureWrap.classList.toggle("hidden", !cultureText);
  els.cultureText.textContent = cultureText;

  renderCandidates(sample.candidates);
  renderRankingSlots(sample.candidates);
  updateValidationState(false);

  els.previousButton.disabled = data.index === 0;
  els.nextButton.disabled = false;
  els.nextButton.textContent =
    data.index === data.total - 1 ? "Submit & Finish Queue" : "Submit & Next";
  updateProgressText(data.progress);
  renderQueueSummary(data.progress);
  renderQueueSwitch(data.progress);
}

function renderCandidates(candidates) {
  els.candidateGrid.innerHTML = "";
  candidates.forEach((candidate) => {
    const node = els.candidateTemplate.content.firstElementChild.cloneNode(true);
    node.querySelector(".candidate-title").textContent = candidate.title;
    const imageButton = node.querySelector(".candidate-image-button");
    const image = node.querySelector(".candidate-image");
    image.src = candidate.image_url;
    image.alt = candidate.title;
    imageButton.addEventListener("click", () => openModal(candidate.image_url));

    const transcriptionWrap = node.querySelector(".candidate-transcription-wrap");
    const transcriptionEl = node.querySelector(".candidate-transcription");
    const transcription = (candidate.transcription || "").trim();
    transcriptionWrap.classList.toggle("hidden", !transcription);
    transcriptionEl.textContent = transcription;

    const groups = node.querySelector(".score-groups");
    DIMENSIONS.forEach((dimension) => {
      const group = els.scoreGroupTemplate.content.firstElementChild.cloneNode(true);
      const dimensionButton = group.querySelector(".dimension-button");
      const marker = group.querySelector(".active-marker");
      const likert = group.querySelector(".likert");

      dimensionButton.textContent = compactDimensionLabel(dimension.label);
      dimensionButton.title = dimension.tooltip;
      dimensionButton.addEventListener("click", () => {
        state.activeTarget = { label: candidate.label, dimension: dimension.key };
        syncActiveTargets();
      });

      for (let i = 1; i <= 5; i += 1) {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = String(i);
        button.setAttribute("aria-label", `${candidate.title} ${dimension.label} ${i}`);
        button.addEventListener("click", () => {
          state.activeTarget = { label: candidate.label, dimension: dimension.key };
          setScore(candidate.label, dimension.key, i);
        });
        button.dataset.label = candidate.label;
        button.dataset.dimension = dimension.key;
        button.dataset.value = String(i);
        likert.appendChild(button);
      }

      group.dataset.label = candidate.label;
      group.dataset.dimension = dimension.key;
      group.dataset.marker = "score-group";
      groups.appendChild(group);

      if (
        !state.activeTarget &&
        !(state.form.scores[candidate.label] && state.form.scores[candidate.label][dimension.key])
      ) {
        state.activeTarget = { label: candidate.label, dimension: dimension.key };
      }

      marker.dataset.label = candidate.label;
      marker.dataset.dimension = dimension.key;
    });

    els.candidateGrid.appendChild(node);
  });

  syncScores();
  syncActiveTargets();
}

function compactDimensionLabel(label) {
  return {
    "Intent Preservation": "Intent / 保意",
    "Cultural Adaptation": "Adapt / 适配",
    "Multimodal Coherence": "Coherence / 图文",
    "Expression Quality": "Quality / 表达",
  }[label] || label;
}

function updateRankingPreview() {
  const ranking =
    state.form.ranking.length === 4
      ? state.form.ranking.map((label) => `Candidate ${label}`).join(" > ")
      : `Selected ${state.form.ranking.length} / 4`;
  els.rankingPreview.textContent = ranking;
}

function renderRankingSlots(candidates) {
  els.rankingSlots.innerHTML = "";
  ["1st / 第一", "2nd / 第二", "3rd / 第三", "4th / 第四"].forEach((slotLabel, index) => {
    const wrapper = document.createElement("div");
    wrapper.className = "ranking-slot";

    const label = document.createElement("div");
    label.className = "ranking-slot-label";
    label.textContent = slotLabel;

    const buttonRow = document.createElement("div");
    buttonRow.className = "ranking-slot-buttons";
    candidates.forEach((candidate) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = candidate.label;
      const currentLabel = state.form.ranking[index] || "";
      const takenElsewhere = state.form.ranking.some((label, position) => position !== index && label === candidate.label);
      button.disabled = takenElsewhere;
      button.classList.toggle("selected", currentLabel === candidate.label);
      button.addEventListener("click", () => {
        applyRankingSlot(index, currentLabel === candidate.label ? "" : candidate.label);
      });
      buttonRow.appendChild(button);
    });

    wrapper.appendChild(label);
    wrapper.appendChild(buttonRow);
    els.rankingSlots.appendChild(wrapper);
  });
  updateRankingPreview();
}

function applyRankingSlot(index, label) {
  const next = state.form.ranking.slice();
  const previousIndex = next.indexOf(label);

  if (previousIndex >= 0) {
    next[previousIndex] = "";
  }
  next[index] = label;
  state.form.ranking = next.filter(Boolean);
  renderRankingSlots(state.currentSample.candidates);
  updateValidationState(false);
  scheduleDraftSave();
}

function collectMissingFields() {
  const missing = { scoreKeys: [], rankingSlots: [] };
  ["A", "B", "C", "D"].forEach((label) => {
    DIMENSIONS.forEach((dimension) => {
      if (!Number.isInteger(state.form.scores[label]?.[dimension.key])) {
        missing.scoreKeys.push(`${label}:${dimension.key}`);
      }
    });
  });
  for (let i = 0; i < 4; i += 1) {
    if (!state.form.ranking[i]) {
      missing.rankingSlots.push(i);
    }
  }
  return missing;
}

function updateValidationState(showMessage) {
  const missing = collectMissingFields();
  document.querySelectorAll(".score-group").forEach((group) => {
    const key = `${group.dataset.label}:${group.dataset.dimension}`;
    group.classList.toggle("missing", missing.scoreKeys.includes(key));
  });
  document.querySelectorAll(".ranking-slot").forEach((slot, index) => {
    slot.classList.toggle("missing", missing.rankingSlots.includes(index));
  });

  if (showMessage && (missing.scoreKeys.length > 0 || missing.rankingSlots.length > 0)) {
    setSaveStatus("Please finish all scores and the comprehensive ranking before clicking Next.", true);
    return false;
  }
  return true;
}

function syncScores() {
  document.querySelectorAll(".likert button").forEach((button) => {
    const { label, dimension, value } = button.dataset;
    const current = state.form.scores[label]?.[dimension];
    button.classList.toggle("selected", current === Number(value));
  });
}

function syncActiveTargets() {
  document.querySelectorAll(".likert button").forEach((button) => {
    const isActive =
      state.activeTarget &&
      button.dataset.label === state.activeTarget.label &&
      button.dataset.dimension === state.activeTarget.dimension;
    button.classList.toggle("active-target", Boolean(isActive));
  });
  document.querySelectorAll(".active-marker").forEach((marker) => {
    const isActive =
      state.activeTarget &&
      marker.dataset.label === state.activeTarget.label &&
      marker.dataset.dimension === state.activeTarget.dimension;
    marker.classList.toggle("hidden", !isActive);
  });
}

function setScore(label, dimension, value) {
  state.form.scores[label][dimension] = value;
  syncScores();
  updateValidationState(false);
  scheduleDraftSave();
}

function allScoresCompleted() {
  return ["A", "B", "C", "D"].every((label) =>
    DIMENSIONS.every((dimension) => Number.isInteger(state.form.scores[label]?.[dimension.key]))
  );
}

function openModal(src) {
  els.modalImage.src = src;
  els.modal.classList.remove("hidden");
}

function closeModal() {
  els.modal.classList.add("hidden");
  els.modalImage.src = "";
}

function payloadForServer() {
  return {
    annotator_id: state.annotatorId,
    queue_name: state.currentQueue,
    sample_id: state.currentSample.sample_id,
    scores: state.form.scores,
    ranking: state.form.ranking,
  };
}

async function persistDraft() {
  if (!state.currentSample) return;
  saveLocalDraft();
  setSaveStatus("Saving draft...");
  try {
    const result = await apiPost("/api/save-draft", payloadForServer());
    setSaveStatus(`Saved to Excel at ${result.timestamp}`);
  } catch (error) {
    setSaveStatus(error.message || "Draft save failed", true);
  }
}

function scheduleDraftSave() {
  saveLocalDraft();
  if (state.saveTimer) {
    window.clearTimeout(state.saveTimer);
  }
  state.saveTimer = window.setTimeout(() => {
    persistDraft();
  }, 500);
}

async function goToSample(index) {
  await persistDraft();
  await loadSample(index);
}

async function switchQueue(queueName) {
  await persistDraft();
  state.currentQueue = queueName;
  await loadConfig();
  await loadSample(0);
}

function toggleGuideline() {
  state.guidelineExpanded = !state.guidelineExpanded;
  els.guidelineCompact.classList.toggle("hidden", state.guidelineExpanded);
  els.guidelineExpanded.classList.toggle("hidden", !state.guidelineExpanded);
  els.guidelineToggle.textContent = state.guidelineExpanded ? "Collapse" : "Expand";
}

function bindEvents() {
  els.annotatorForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const annotatorId = els.annotatorId.value.trim();
    if (!annotatorId) return;
    state.annotatorId = annotatorId;
    localStorage.setItem(localCurrentKey(), annotatorId);
    els.gate.classList.add("hidden");
    els.app.classList.remove("hidden");
    await loadConfig();
    await loadSample(0);
  });

  els.previousButton.addEventListener("click", async () => {
    if (state.currentIndex > 0) {
      await goToSample(state.currentIndex - 1);
    }
  });

  els.nextButton.addEventListener("click", async () => {
    if (!updateValidationState(true)) {
      return;
    }
    setSaveStatus("Submitting completed annotation...");
    try {
      const result = await apiPost("/api/submit", payloadForServer());
      localStorage.removeItem(localDraftKey(state.currentSample.sample_id));
      await loadConfig();
      if (state.currentIndex < state.currentQueueTotal - 1) {
        await loadSample(state.currentIndex + 1);
      } else {
        updateProgressText(result.progress);
        renderQueueSummary(result.progress);
        renderQueueSwitch(result.progress);
        setSaveStatus("Queue complete. You can switch directions or export the workbook.");
      }
    } catch (error) {
      setSaveStatus(error.message || "Submission failed", true);
    }
  });

  els.guidelineToggle.addEventListener("click", toggleGuideline);
  els.rankingResetButton.addEventListener("click", () => {
    state.form.ranking = [];
    renderRankingSlots(state.currentSample.candidates);
    updateValidationState(false);
    scheduleDraftSave();
  });
  els.modalClose.addEventListener("click", closeModal);
  els.modal.addEventListener("click", (event) => {
    if (event.target === els.modal) closeModal();
  });

  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      closeModal();
      return;
    }
    if (!state.activeTarget) return;
    if (/^[1-5]$/.test(event.key)) {
      setScore(state.activeTarget.label, state.activeTarget.dimension, Number(event.key));
    }
  });

  window.addEventListener("beforeunload", () => {
    if (!state.currentSample) return;
    saveLocalDraft();
    const payload = JSON.stringify(payloadForServer());
    navigator.sendBeacon("/api/save-draft", new Blob([payload], { type: "application/json" }));
  });
}

async function bootFromLocalStorage() {
  const cachedAnnotator = localStorage.getItem(localCurrentKey());
  if (!cachedAnnotator) return;
  state.annotatorId = cachedAnnotator;
  els.annotatorId.value = cachedAnnotator;
  els.gate.classList.add("hidden");
  els.app.classList.remove("hidden");
  await loadConfig();
  await loadSample(0);
}

bindEvents();
bootFromLocalStorage().catch((error) => {
  setSaveStatus(error.message || "Initialization failed", true);
});
