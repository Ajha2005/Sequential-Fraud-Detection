const models = [
  { name: "XGBoost+ · no history", pr: 0.5668, roc: 0.8930, family: "tree", type: "Boosted tree" },
  { name: "XGBoost+ · with history", pr: 0.5580, roc: 0.8956, family: "tree", type: "Boosted tree" },
  { name: "XGBoost · original", pr: 0.5376, roc: 0.8837, family: "tree", type: "Boosted tree" },
  { name: "LSTM", pr: 0.4744, roc: 0.8528, family: "sequence", type: "Sequence model" },
  { name: "Transformer", pr: 0.4711, roc: 0.8502, family: "sequence", type: "Sequence model" },
  { name: "Logistic regression", pr: 0.3975, roc: 0.8487, family: "baseline", type: "Baseline" },
  { name: "Blend · XGBoost+ / LSTM", pr: 0.5604, roc: 0.8957, family: "blend", type: "Ensemble blend" },
];

const chart = document.querySelector("#barChart");
const urlNames = { overview: "overview", results: "results", fault: "fault" };
let activeTab = "overview";
let counted = false;

function renderChart(filter = "all") {
  const visible = models.filter((model) => {
    if (filter === "all") return true;
    if (filter === "tree") return model.family === "tree" || model.family === "blend";
    return model.family === "sequence";
  });
  chart.innerHTML = visible.map((model, index) => `
    <div class="model-row" style="--row:${index}">
      <span class="model-name">${model.name}</span>
      <span class="model-track" role="img" aria-label="${model.name}: PR-AUC ${model.pr.toFixed(4)}, ROC-AUC ${model.roc.toFixed(4)}, ${model.type}" title="${model.type} · ROC–AUC ${model.roc.toFixed(4)} · PR–AUC ${model.pr.toFixed(4)}">
        <span class="model-fill ${model.family}" style="width:${(model.pr / 0.6) * 100}%"></span>
      </span>
      <span class="model-score">${model.pr.toFixed(4)}</span>
    </div>
  `).join("");
}

function animateKpis() {
  if (counted || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  counted = true;
  document.querySelectorAll("[data-count]").forEach((element) => {
    const target = Number(element.dataset.count);
    const duration = 700;
    const start = performance.now();
    const decimals = element.dataset.format === "integer" ? 0 : target === 4.5 ? 1 : 4;
    const tick = (now) => {
      const progress = Math.min((now - start) / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      const value = target * eased;
      element.textContent = element.dataset.format === "integer"
        ? Math.round(value).toLocaleString("en-US")
        : `${value.toFixed(decimals)}${element.dataset.format === "percent" ? "%" : ""}`;
      if (progress < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  });
}

function activateTab(name, updateHash = true) {
  if (!urlNames[name]) name = "overview";
  activeTab = name;
  document.querySelectorAll("[data-tab]").forEach((tab) => {
    const selected = tab.dataset.tab === name;
    tab.classList.toggle("active", selected);
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
  });
  document.querySelectorAll("[data-panel]").forEach((panel) => {
    const selected = panel.dataset.panel === name;
    panel.hidden = !selected;
    panel.classList.toggle("active", selected);
  });
  if (updateHash && location.hash !== `#${urlNames[name]}`) history.replaceState(null, "", `#${urlNames[name]}`);
  if (name === "overview") animateKpis();
  if (name === "results") renderChart(document.querySelector(".filter-button.active")?.dataset.filter || "all");
}

document.querySelectorAll("[data-tab]").forEach((tab) => {
  tab.addEventListener("click", () => activateTab(tab.dataset.tab));
  tab.addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
    event.preventDefault();
    const tabs = [...document.querySelectorAll(".masthead [role=tab]")];
    const index = tabs.indexOf(tab);
    const next = tabs[(index + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length];
    next.focus();
    activateTab(next.dataset.tab);
  });
});

document.addEventListener("keydown", (event) => {
  if (!["ArrowLeft", "ArrowRight"].includes(event.key) || /INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) return;
  const tabs = [...document.querySelectorAll(".masthead [role=tab]")];
  const index = tabs.findIndex((tab) => tab.dataset.tab === activeTab);
  const next = tabs[(index + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length];
  next.focus();
  activateTab(next.dataset.tab);
});

document.querySelectorAll("[data-go]").forEach((button) => button.addEventListener("click", () => activateTab(button.dataset.go)));
document.querySelectorAll(".filter-button").forEach((button) => button.addEventListener("click", () => {
  document.querySelectorAll(".filter-button").forEach((item) => item.classList.toggle("active", item === button));
  renderChart(button.dataset.filter);
}));
window.addEventListener("hashchange", () => activateTab(location.hash.slice(1), false));
renderChart();
const initial = location.hash.slice(1);
activateTab(initial === "fault" ? "fault" : initial === "results" ? "results" : "overview", false);

