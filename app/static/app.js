const form = document.querySelector("#upload-form");
const fileInput = document.querySelector("#file");
const errorBox = document.querySelector("#error");
const results = document.querySelector("#results");
const button = document.querySelector("#submit");
const byId = (id) => document.getElementById(id);
fileInput.addEventListener("change", () => { byId("file-label").textContent = fileInput.files[0]?.name || "Выберите CSV-файл"; });
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorBox.hidden = true;
  results.hidden = true;
  button.disabled = true;
  button.textContent = "Анализируем…";
  try {
    const response = await fetch(form.action, {method: "POST", body: new FormData(form)});
    const type = response.headers.get("content-type") || "";
    const body = type.includes("application/json") ? await response.json() : await response.text();
    if (!response.ok) throw new Error(typeof body === "string" ? body : body.error?.message || "Не удалось выполнить анализ");
    if (!body.data || !body.anomalies || !body.change_points || !body.metadata) throw new Error("Получен неожиданный формат результата");
    renderResults(body, fileInput.files[0]?.name);
    loadHistory();
  } catch (error) {
    errorBox.textContent = error.message || "Не удалось связаться с приложением";
    errorBox.hidden = false;
  } finally {
    button.disabled = false;
    button.textContent = "Запустить анализ";
  }
});
function renderResults(result, filename) {
  const data = result.data;
  const anomalies = result.anomalies.items;
  const changes = result.change_points.items;
  const meta = result.metadata;
  byId("count-points").textContent = data.length;
  byId("count-anomalies").textContent = anomalies.length;
  byId("count-changes").textContent = changes.length;
  byId("result-subtitle").textContent = filename || "Результат анализа";
  const warnings = [];
  if (meta.imputed_count) warnings.push(`Заполнено пропусков: ${meta.imputed_count}`);
  if (meta.duplicate_group_count) warnings.push(`Повторяющиеся даты объединены усреднением: ${meta.duplicate_group_count}`);
  if (meta.is_regular === false) warnings.push("Интервалы между наблюдениями нерегулярны");
  byId("warnings").textContent = warnings.join(" · ");
  byId("warnings").hidden = !warnings.length;
  const rows = byId("event-rows");
  rows.replaceChildren();
  const events = [...anomalies.map(item => ({...item, type: "Аномалия"})), ...changes.map(item => ({...item, type: "Изменение"}))].sort((a,b) => a.index - b.index);
  for (const item of events) {
    const row = document.createElement("tr");
    for (const value of [item.type, item.timestamp, item.value ?? "—", item.score == null ? "—" : Number(item.score).toFixed(2)]) {
      const cell = document.createElement("td"); cell.textContent = value; row.appendChild(cell);
    }
    rows.appendChild(row);
  }
  byId("empty-events").hidden = events.length > 0;
  const anomalyMethod = String(result.anomalies.method || "не указан").toUpperCase();
  const changeMethod = String(result.change_points.method || "не указан").replace(/_rbf$/i, "").toUpperCase();
  const model = result.change_points.parameters?.model;
  byId("methods").textContent = `Аномалии: ${anomalyMethod} · Структурные изменения: ${changeMethod}${model ? `, модель ${String(model).toUpperCase()}` : ""}`;
  results.hidden = false;
  const filled = data.filter((_, index) => meta.imputed_mask?.[index]);
  byId("imputed-legend").hidden = !filled.length;
  if (!window.Plotly) { byId("chart-error").hidden = false; return; }
  byId("chart-error").hidden = true;
  const traces = [
    {x:data.map(x=>x.timestamp),y:data.map(x=>x.value),mode:"lines",name:"Значения",line:{color:"#8fbce9",width:2}},
    {x:anomalies.map(x=>x.timestamp),y:anomalies.map(x=>x.value),mode:"markers",name:"Аномалии",marker:{color:"#f09d87",size:9}},
    {x:filled.map(x=>x.timestamp),y:filled.map(x=>x.value),mode:"markers",name:"Заполненный пропуск",marker:{color:"#c3b1e5",size:9,symbol:"circle-open",line:{width:2}}}
  ];
  const shapes = changes.map(x=>({type:"line",xref:"x",yref:"paper",x0:x.timestamp,x1:x.timestamp,y0:0,y1:1,line:{color:"#e2be72",width:2,dash:"dot"}}));
  Plotly.react("chart",traces,{margin:{l:55,r:20,t:20,b:55},paper_bgcolor:"#242830",plot_bgcolor:"#242830",font:{family:"Segoe UI, sans-serif",color:"#c4ccd6"},xaxis:{gridcolor:"#444d58",title:{text:"Время"}},yaxis:{gridcolor:"#444d58",title:{text:"Значение"}},shapes,showlegend:false},{responsive:true,displaylogo:false});
}

async function loadHistory() {
  const status = byId("history-status");
  const rows = byId("history-rows");
  status.textContent = "Загружаем историю…";
  rows.replaceChildren();
  try {
    const response = await fetch("/history");
    if (!response.ok) throw new Error("Не удалось загрузить историю");
    const runs = await response.json();
    status.textContent = runs.length ? "Время показано в часовом поясе вашего браузера" : "Пока нет сохранённых анализов";
    for (const [id, createdAt, filename] of runs) {
      const row = document.createElement("tr");
      const name = document.createElement("td"); name.textContent = filename;
      const date = document.createElement("td");
      const parsed = new Date(createdAt);
      date.textContent = Number.isNaN(parsed.getTime()) ? createdAt : parsed.toLocaleString("ru-RU");
      const action = document.createElement("td");
      const open = document.createElement("button"); open.type = "button"; open.textContent = "Открыть";
      open.addEventListener("click", () => openRun(id, filename));
      action.appendChild(open); row.append(name, date, action); rows.appendChild(row);
    }
  } catch (error) { status.textContent = error.message || "Не удалось загрузить историю"; }
}
async function openRun(id, filename) {
  const status = byId("history-status");
  try {
    const response = await fetch(`/history/${id}`);
    if (!response.ok) throw new Error("Не удалось открыть результат");
    const result = await response.json();
    if (!result.data || !result.anomalies || !result.change_points || !result.metadata) throw new Error("Получен неожиданный формат результата");
    renderResults(result, filename);
    results.scrollIntoView({behavior: "smooth", block: "start"});
  } catch (error) { status.textContent = error.message || "Не удалось открыть результат"; }
}
byId("history-refresh").addEventListener("click", loadHistory);
loadHistory();