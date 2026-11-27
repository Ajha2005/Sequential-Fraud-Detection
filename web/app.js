const models = [
  { name: "XGBoost+ · no history", value: 0.567, family: "tree" },
  { name: "XGBoost+ · with history", value: 0.558, family: "tree" },
  { name: "XGBoost · original", value: 0.538, family: "tree" },
  { name: "LSTM", value: 0.474, family: "sequence" },
  { name: "Transformer", value: 0.471, family: "sequence" },
  { name: "Logistic regression", value: 0.398, family: "baseline" },
];

const chart = document.querySelector("#barChart");

function renderChart(filter = "all") {
  const visible = models.filter((model) => filter === "all" || model.family === filter);
  chart.innerHTML = visible.map((model) => `
    <div class="model-row">
      <span class="model-name">${model.name}</span>
      <span class="model-track"><span class="model-fill ${model.family}" style="width:${(model.value / 0.6) * 100}%"></span></span>
      <span class="model-score">${model.value.toFixed(3)}</span>
    </div>
  `).join("");
}

renderChart();

function activateTab(name) {
  document.querySelectorAll(".top-tab").forEach((tab) => {
    const selected = tab.dataset.tab === name;
    tab.classList.toggle("active", selected);
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    const selected = panel.dataset.panel === name;
    panel.hidden = !selected;
    panel.classList.toggle("active", selected);
  });
}

document.querySelectorAll(".top-tab").forEach((tab, index, tabs) => {
  tab.addEventListener("click", () => activateTab(tab.dataset.tab));
  tab.addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
    event.preventDefault();
    const direction = event.key === "ArrowRight" ? 1 : -1;
    tabs[(index + direction + tabs.length) % tabs.length].focus();
    tabs[(index + direction + tabs.length) % tabs.length].click();
  });
});

document.querySelectorAll(".filter-button").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll(".filter-button").forEach((item) => item.classList.remove("active"));
    button.classList.add("active");
    renderChart(button.dataset.filter);
  });
});

