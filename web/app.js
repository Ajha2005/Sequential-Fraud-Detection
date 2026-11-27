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

document.querySelectorAll(".filter-button").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll(".filter-button").forEach((item) => item.classList.remove("active"));
    button.classList.add("active");
    renderChart(button.dataset.filter);
  });
});

