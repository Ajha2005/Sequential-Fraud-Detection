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
  const visible = models.filter((model) => {
    if (filter === "all") return true;
    if (filter === "tree") return model.family === "tree";
    return model.family === "sequence";
  });

  chart.innerHTML = visible.map((model) => `
    <div class="bar-row">
      <span class="bar-label" title="${model.name}">${model.name}</span>
      <span class="bar-track"><span class="bar-fill ${model.family}" style="width:${(model.value / 0.6) * 100}%"></span></span>
      <span class="bar-value">${model.value.toFixed(3)}</span>
    </div>
  `).join("");
}

function showView(viewName) {
  document.querySelectorAll(".page").forEach((page) => {
    page.classList.toggle("active", page.id === viewName);
  });
  document.querySelectorAll(".nav-link").forEach((link) => {
    link.classList.toggle("active", link.dataset.view === viewName);
  });
  const activeLink = document.querySelector(`.nav-link[data-view="${viewName}"]`);
  document.querySelector("#crumbCurrent").textContent = activeLink?.textContent.trim() || "Overview";
  document.querySelector("#sidebar").classList.remove("open");
  window.scrollTo({ top: 0, behavior: "smooth" });
}

renderChart();

document.querySelectorAll(".filter-button").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll(".filter-button").forEach((item) => item.classList.remove("active"));
    button.classList.add("active");
    renderChart(button.dataset.filter);
  });
});

document.querySelectorAll(".nav-link").forEach((link) => {
  link.addEventListener("click", () => showView(link.dataset.view));
});

document.querySelectorAll("[data-goto]").forEach((button) => {
  button.addEventListener("click", () => showView(button.dataset.goto));
});

document.querySelector("#menuToggle").addEventListener("click", () => {
  document.querySelector("#sidebar").classList.toggle("open");
});

