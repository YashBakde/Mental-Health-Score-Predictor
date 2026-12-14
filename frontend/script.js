"use strict";

/* ==========================================================================
   Student mental health score estimator: frontend logic
   Talks to the FastAPI backend in main.py:
     GET  /         health check
     POST /predict  { age, gender, country, ... } -> { predicted_mental_health_score }
   ========================================================================== */

/* ---------- Configuration ---------- */

// Where your FastAPI server is running. Change this if you use another host or port,
// or after you deploy the backend (for example "https://my-api.onrender.com").
const API_BASE_URL = "https://mental-health-score-predictor-sosx.onrender.com/".replace(/\/+$/, "");
const REQUEST_TIMEOUT_MS = 15000;
const HEALTH_TIMEOUT_MS = 4000;

/* ---------- Facts from the training notebook (5,000 students) ---------- */

const SCORE_SCALE = { min: 3, max: 10 };
const SCORE_STATS = { average: 6.23, q1: 5.1, q3: 7.1 };
const MODEL_TYPICAL_ERROR = 0.35; // mean absolute error of the saved Random Forest on test data

// Range of each numeric column in the training data. Answers outside it still work,
// but the model has never seen anything like them.
const TRAINING_RANGES = {
  age: { label: "age", range: [18, 24] },
  avg_daily_usage_hours: { label: "daily social media hours", range: [1, 8.8] },
  daily_unlocks: { label: "phone unlocks", range: [62, 273] },
  study_hours: { label: "study hours", range: [0.3, 8.3] },
  physical_activity_hours: { label: "physical activity hours", range: [0, 4.1] },
  sleep_hours_per_night: { label: "sleep hours", range: [3.6, 9.9] },
};

/* ---------- Validation rules that mirror the Pydantic model in main.py ---------- */

const NUMBER_RULES = {
  age: { label: "Age", min: 10, max: 100, integer: true },
  avg_daily_usage_hours: { label: "Social media hours per day", min: 0, max: 24 },
  daily_unlocks: { label: "Phone unlocks per day", min: 0, integer: true },
  study_hours: { label: "Study hours", min: 0, max: 24 },
  physical_activity_hours: { label: "Physical activity hours", min: 0, max: 24 },
  sleep_hours_per_night: { label: "Sleep hours", min: 0, max: 24 },
};

const FIELD_LABELS = {
  ...Object.fromEntries(Object.entries(NUMBER_RULES).map(([name, rule]) => [name, rule.label])),
  gender: "Gender",
  country: "Country",
  academic_level: "Academic level",
  most_used_platform: "Most-used platform",
  purpose_of_use: "Purpose of use",
  stress_level: "Stress level",
};

const VERDICTS = {
  low: {
    headline: "Lower than most students in the data.",
    detail: `About a quarter of students scored below ${SCORE_STATS.q1}.`,
  },
  mid: {
    headline: "Close to the typical student in the data.",
    detail: `Half of students scored between ${SCORE_STATS.q1} and ${SCORE_STATS.q3}.`,
  },
  high: {
    headline: "Higher than most students in the data.",
    detail: `About a quarter of students scored above ${SCORE_STATS.q3}.`,
  },
};

/* ---------- Elements ---------- */

const $ = (id) => document.getElementById(id);

const form = $("predict-form");
const submitBtn = $("submit-btn");
const errorBox = $("form-errors");

const statusBtn = $("api-status");
const statusText = $("api-status-text");

const resultPanel = $("result-panel");
const resultEmpty = $("result-empty");
const resultBox = $("result");
const scoreValue = $("score-value");
const scoreVerdict = $("score-verdict");
const scoreDetail = $("score-detail");
const scoreAccuracy = $("score-accuracy");
const rangeNote = $("range-note");
const scaleTrack = $("scale-track");
const scaleLabels = $("scale-labels");
const marker = $("marker");

const API_HOST = new URL(API_BASE_URL).host;
const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

/* ---------- API calls ---------- */

class ApiError extends Error {
  constructor(kind, details = {}) {
    super(kind);
    this.kind = kind; // "network" | "timeout" | "http" | "bad-response"
    this.details = details;
  }
}

async function fetchWithTimeout(url, options, timeoutMs) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } catch (error) {
    throw new ApiError(error.name === "AbortError" ? "timeout" : "network");
  } finally {
    clearTimeout(timer);
  }
}

async function requestPrediction(payload) {
  const response = await fetchWithTimeout(
    `${API_BASE_URL}/predict`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(payload),
    },
    REQUEST_TIMEOUT_MS
  );

  if (!response.ok) {
    let body = null;
    try {
      body = await response.json();
    } catch (_) {
      /* the server did not send JSON */
    }
    throw new ApiError("http", { status: response.status, body });
  }

  const data = await response.json();
  if (typeof data.predicted_mental_health_score !== "number") {
    throw new ApiError("bad-response");
  }
  return data.predicted_mental_health_score;
}

async function checkApi() {
  setApiStatus("checking");
  try {
    const response = await fetchWithTimeout(`${API_BASE_URL}/`, {}, HEALTH_TIMEOUT_MS);
    setApiStatus(response.ok ? "online" : "offline");
  } catch (_) {
    setApiStatus("offline");
  }
}

function setApiStatus(state) {
  statusBtn.dataset.state = state;
  statusText.textContent = {
    checking: "Checking API…",
    online: `API connected (${API_HOST})`,
    offline: `Can’t reach ${API_HOST}. Retry`,
  }[state];
}

/* ---------- Reading and validating the form ---------- */

function readForm() {
  const text = (name) => form.elements[name].value;
  const number = (name) => {
    const raw = form.elements[name].value.trim();
    return raw === "" ? NaN : Number(raw);
  };

  // Keys match the Pydantic model (StudentData) in main.py exactly.
  return {
    age: number("age"),
    gender: text("gender"),
    country: text("country"),
    academic_level: text("academic_level"),
    most_used_platform: text("most_used_platform"),
    purpose_of_use: text("purpose_of_use"),
    avg_daily_usage_hours: number("avg_daily_usage_hours"),
    daily_unlocks: number("daily_unlocks"),
    study_hours: number("study_hours"),
    physical_activity_hours: number("physical_activity_hours"),
    sleep_hours_per_night: number("sleep_hours_per_night"),
    stress_level: text("stress_level"),
  };
}

function validate(payload) {
  const problems = [];

  for (const [field, rule] of Object.entries(NUMBER_RULES)) {
    const value = payload[field];
    if (!Number.isFinite(value)) {
      problems.push({ field, text: `${rule.label}: enter a number.` });
    } else if (rule.integer && !Number.isInteger(value)) {
      problems.push({ field, text: `${rule.label}: use a whole number.` });
    } else if (value < rule.min || (rule.max !== undefined && value > rule.max)) {
      const bounds =
        rule.max !== undefined ? `between ${rule.min} and ${rule.max}` : `${rule.min} or more`;
      problems.push({ field, text: `${rule.label}: must be ${bounds}.` });
    }
  }

  return problems;
}

/* ---------- Error display ---------- */

function clearErrors() {
  errorBox.hidden = true;
  errorBox.replaceChildren();
  for (const element of form.querySelectorAll("[aria-invalid]")) {
    element.removeAttribute("aria-invalid");
  }
}

function showErrors({ title, problems = [], hint = null }) {
  errorBox.replaceChildren();

  const heading = document.createElement("p");
  heading.className = "error-title";
  heading.textContent = title;
  errorBox.append(heading);

  if (problems.length > 0) {
    const list = document.createElement("ul");
    for (const problem of problems) {
      const item = document.createElement("li");
      item.textContent = problem.text;
      list.append(item);
    }
    errorBox.append(list);
  }

  if (hint) errorBox.append(hint);
  errorBox.hidden = false;

  const fields = problems.map((problem) => problem.field).filter((name) => form.elements[name]);
  for (const name of fields) form.elements[name].setAttribute("aria-invalid", "true");
  if (fields.length > 0) form.elements[fields[0]].focus();
}

function buildStartHint() {
  const hint = document.createElement("p");
  hint.append("Start the backend from the folder that holds ");
  hint.append(code("main.py"), " and ", code("Mental_Health_Model.pkl"), ": ");
  hint.append(code("uvicorn main:app --reload"));
  return hint;
}

function code(text) {
  const element = document.createElement("code");
  element.textContent = text;
  return element;
}

function handlePredictionError(error) {
  if (!(error instanceof ApiError)) {
    console.error(error);
    showErrors({ title: "Something went wrong in the page. Open the browser console for details." });
    return;
  }

  if (error.kind === "network" || error.kind === "timeout") {
    setApiStatus("offline");
    showErrors({
      title:
        error.kind === "timeout"
          ? `The API at ${API_HOST} took too long to answer.`
          : `Can’t reach the API at ${API_HOST}.`,
      hint: buildStartHint(),
    });
    return;
  }

  if (error.kind === "http" && error.details.status === 422) {
    // FastAPI validation errors look like { detail: [{ loc: ["body", "age"], msg: "..." }] }
    const detail = error.details.body && error.details.body.detail;
    const problems = Array.isArray(detail)
      ? detail.map((item) => {
          const field = Array.isArray(item.loc) ? item.loc[item.loc.length - 1] : undefined;
          const label = FIELD_LABELS[field] || field || "Input";
          return { field, text: `${label}: ${item.msg}.` };
        })
      : [];
    showErrors({ title: "The API rejected some answers.", problems });
    return;
  }

  if (error.kind === "http") {
    showErrors({
      title: `The API returned an error (${error.details.status}).`,
      problems: [{ text: "Check the terminal running uvicorn for the full error message." }],
    });
    return;
  }

  showErrors({
    title: "The API answered, but not with a score.",
    problems: [{ text: "Check that main.py still returns predicted_mental_health_score." }],
  });
}

/* ---------- Result display ---------- */

function scorePosition(score) {
  const { min, max } = SCORE_SCALE;
  return Math.min(100, Math.max(0, ((score - min) / (max - min)) * 100));
}

function layoutScale() {
  const q1 = scorePosition(SCORE_STATS.q1);
  const q3 = scorePosition(SCORE_STATS.q3);

  $("zone-low").style.flexBasis = `${q1}%`;
  $("zone-mid").style.flexBasis = `${q3 - q1}%`;
  $("zone-high").style.flexBasis = `${100 - q3}%`;
  $("tick-avg").style.left = `${scorePosition(SCORE_STATS.average)}%`;

  const labels = [
    { value: SCORE_SCALE.min, edge: "start" },
    { value: SCORE_STATS.q1 },
    { value: SCORE_STATS.average, caption: "average" },
    { value: SCORE_STATS.q3 },
    { value: SCORE_SCALE.max, edge: "end" },
  ];

  for (const item of labels) {
    const label = document.createElement("span");
    label.className = "scale-label";
    if (item.edge) label.dataset.edge = item.edge;
    label.style.left = `${scorePosition(item.value)}%`;

    const number = document.createElement("span");
    number.textContent = String(Math.round(item.value * 10) / 10);
    label.append(number);

    if (item.caption) {
      const caption = document.createElement("span");
      caption.textContent = item.caption;
      label.append(caption);
    }
    scaleLabels.append(label);
  }
}

function describeOutOfRange(payload) {
  const outside = [];
  for (const [field, { label, range }] of Object.entries(TRAINING_RANGES)) {
    const value = payload[field];
    if (value < range[0] || value > range[1]) {
      outside.push(`${label} ${value} (the data covers ${range[0]} to ${range[1]})`);
    }
  }
  return outside;
}

let hasShownResult = false;

function showResult(score, payload) {
  const zone = score < SCORE_STATS.q1 ? "low" : score > SCORE_STATS.q3 ? "high" : "mid";
  const diff = score - SCORE_STATS.average;
  const average = SCORE_STATS.average.toFixed(1);

  resultEmpty.hidden = true;
  resultBox.hidden = false;

  scoreValue.textContent = score.toFixed(1);
  scoreValue.title = `Model output: ${score}`;
  scoreVerdict.textContent = VERDICTS[zone].headline;

  const comparison =
    Math.abs(diff) < 0.05
      ? `That’s right at the dataset average of ${average}.`
      : `That’s ${Math.abs(diff).toFixed(1)} ${diff > 0 ? "above" : "below"} the dataset average of ${average}.`;
  scoreDetail.textContent = `${VERDICTS[zone].detail} ${comparison}`;
  scoreAccuracy.textContent =
    `On students it had not seen, the model was typically within about ${MODEL_TYPICAL_ERROR} points of the real score.`;

  const outside = describeOutOfRange(payload);
  rangeNote.hidden = outside.length === 0;
  rangeNote.textContent =
    outside.length > 0
      ? `Some answers are outside what the model learned from: ${outside.join("; ")}. Treat this estimate with extra caution.`
      : "";

  scaleTrack.dataset.active = zone;
  scaleTrack.setAttribute(
    "aria-label",
    `Score scale from ${SCORE_SCALE.min} to ${SCORE_SCALE.max}. This score, ${score.toFixed(1)}, is in the ${
      { low: "lowest quarter", mid: "middle half", high: "highest quarter" }[zone]
    } of students in the data.`
  );

  // Slide the marker in from the left the first time, and from its old spot afterwards.
  if (!hasShownResult) marker.style.left = "0%";
  void marker.offsetWidth; // let the browser register the starting position
  marker.style.left = `${scorePosition(score)}%`;
  hasShownResult = true;

  // Replay the highlighter swipe behind the number.
  scoreValue.classList.remove("is-revealed");
  void scoreValue.offsetWidth;
  scoreValue.classList.add("is-revealed");

  // On narrow screens the result sits below the form, so bring it into view.
  if (window.matchMedia("(max-width: 61.99rem)").matches) {
    resultPanel.scrollIntoView({
      behavior: prefersReducedMotion.matches ? "auto" : "smooth",
      block: "start",
    });
  }
}

function resetResult() {
  hasShownResult = false;
  resultBox.hidden = true;
  resultEmpty.hidden = false;
  scoreValue.classList.remove("is-revealed");
  delete scaleTrack.dataset.active;
}

/* ---------- Events ---------- */

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearErrors();

  const payload = readForm();
  const problems = validate(payload);
  if (problems.length > 0) {
    resetResult();
    showErrors({ title: "Check these answers:", problems });
    return;
  }

  submitBtn.disabled = true;
  submitBtn.textContent = "Estimating…";

  try {
    const score = await requestPrediction(payload);
    setApiStatus("online");
    showResult(score, payload);
  } catch (error) {
    resetResult();
    handlePredictionError(error);
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Estimate score";
  }
});

form.addEventListener("reset", () => {
  clearErrors();
  resetResult();
});

form.addEventListener("input", (event) => {
  if (event.target.hasAttribute("aria-invalid")) event.target.removeAttribute("aria-invalid");
});

statusBtn.addEventListener("click", checkApi);

/* ---------- Start ---------- */

layoutScale();
checkApi();
