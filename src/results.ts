import type { Result, Setup } from "./analysis.ts";
import type { SavedRun } from "./history.ts";
import { drawPrecisionRecall, drawScatter, type ModelKey } from "./charts.ts";
import {
  shortlist, acrossSplits, classScores, classificationMetrics, precisionRecall, regressionMetrics, splitScores, type SplitScores,
} from "./metrics.ts";

const integer = new Intl.NumberFormat("en");
const decimal = new Intl.NumberFormat("en", { maximumFractionDigits: 2 });
const percent = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 });
export const count = (value: number) => integer.format(value);
const measure = (value: number) => Number.isFinite(value) ? decimal.format(value) : "—";
export const escape = (value: string) => value.replace(/&/g, "&amp;").replace(/</g, "&lt;")
  .replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");

const kumoName = "Kumo Tabular Small";
export const plannedSplits = 10;

export type ResultsView = {
  stop(): void;
  splitCount(): number;
  addSplit(result: Result): void;
  setRunning(running: boolean): void;
};
type Splits = { scores: SplitScores[]; running: boolean };
type Section = { stop(): void; show(): void };

type Model = { key: ModelKey; name: string };

function modelList(baseline: string): Model[] {
  return [
    { key: "kumo", name: kumoName },
    { key: "baseline", name: baseline },
    { key: "forest", name: "Random Forest" },
  ];
}

function modelLabel({ key, name }: Model) {
  return `<i class="model-marker ${key}" aria-hidden="true"></i>${name}`;
}

export function emptyResults(container: HTMLElement, setup: Setup) {
  const models = modelList(setup.task === "classification" ? "Logistic regression" : "Linear regression");
  container.innerHTML = `
    <div class="empty">
      <div class="empty-diagram" aria-hidden="true">
        <div class="diagram-source"><span></span><span></span><span></span><span></span><span></span></div>
        <div class="diagram-connector"></div>
        <div class="diagram-models"><span></span><span></span><span></span></div>
      </div>
      <h3>Compare three models on the same test rows</h3>
      <p>Run the comparison to see how the models predict <strong>${escape(setup.outcome.name.toLowerCase())}</strong>.</p>
    </div>
    <div class="empty-footer">
      ${models.map((model) => `<span>${modelLabel(model)}</span>`).join("")}
    </div>`;
}

type Metric = {
  id: string;
  name: string;
  direction: "higher" | "lower";
  format: (value: number) => string;
  values: number[];
  scope?: string;
  reference?: { value: number; note: string };
};

// Stratified splits keep class shares fixed, so the no-model scores apply to every split.
function metricTable(caption: string, metrics: Metric[], models: Model[], cell: (metric: Metric, model: number) => string) {
  const reference = metrics.some((metric) => metric.reference);
  return `<div class="table-wrap">
    <table class="metrics">
      <caption class="sr-only">${caption}</caption>
      <thead><tr><th scope="col">Metric</th>
      ${models.map((model) => `<th scope="col">${modelLabel(model)}</th>`).join("")}
      ${reference ? `<th scope="col">No model</th>` : ""}</tr></thead>
      <tbody>${metrics.map((metric) => `<tr>
        <th scope="row">${metric.name} <small>${metric.scope ? `${escape(metric.scope)} · ` : ""}${metric.direction === "higher" ? "↑ Higher" : "↓ Lower"} is better</small></th>
        ${models.map((_, model) => `<td data-model="${models[model].name}">${cell(metric, model)}</td>`).join("")}
        ${reference ? `<td data-model="No model" class="reference">${metric.reference
    ? `${metric.format(metric.reference.value)} <small>${metric.reference.note}</small>` : "—"}</td>` : ""}</tr>`).join("")}</tbody>
    </table>
  </div>`;
}

const splitValue = (metric: Metric, model: number) => metric.format(metric.values[model]);

function stability(metrics: Metric[], models: Model[], { scores, running }: Splits, testCount: number) {
  const done = scores.length;
  const remaining = plannedSplits - done;
  const more = `${remaining} more ${remaining === 1 ? "split" : "splits"}`;
  const action = running
    ? `<p class="stability-running">Running split ${done + 1} of ${plannedSplits}…</p>`
    : remaining > 0 ? `<button type="button" class="secondary" id="repeat-splits">Repeat on ${more}</button>` : "";
  if (done < 2) {
    return `<div class="chart-heading"><div><h3>Across splits</h3>
      <p>The scores above use one split with ${count(testCount)} test rows. A gap between models can shrink or reverse on another split.</p></div></div>
      ${action}
      ${running ? "" : `<p class="chart-note">Each repeat takes about as long as one run. The first run downloads the model if needed.</p>`}`;
  }
  const [primary] = metrics;
  const summary = new Map(metrics.map((metric) => [metric, acrossSplits(scores, metric.id, metric.direction)]));
  const wins = summary.get(primary)!.map(({ best }) => best);
  const tied = wins.reduce((sum, value) => sum + value, 0) > done;
  return `<div class="chart-heading"><div><h3>Across ${done} splits</h3>
    <p>Mean score, with the lowest and highest below it. Each split reshuffles the same rows into training and test sets.</p></div></div>
    ${metricTable(`Model metrics across ${done} splits`, metrics, models, (metric, model) => {
    const { mean, min, max } = summary.get(metric)![model];
    return `${metric.format(mean)} <small>${metric.format(min)} to ${metric.format(max)}</small>`;
  })}
    <p class="chart-note">${primary.direction === "higher" ? "Highest" : "Lowest"} ${primary.name.toLowerCase()}${primary.scope ? ` for ${escape(primary.scope)}` : ""}:
      ${models.map(({ name }, index) => `${name} in ${wins[index]}${index ? "" : ` of ${done} splits`}`).join(", ")}.${tied ? " A tie counts for each tied model." : ""}</p>
    ${action}`;
}

function resultScope(result: Result) {
  const { setup, trainCount, testCount } = result;
  return `<div class="result-scope">
    <div><h3>${escape(setup.outcome.name)}</h3>
      <p>${count(trainCount)} training · ${count(testCount)} test · ${setup.predictors.length} predictors</p></div>

  </div>`;
}

function confusionTable(matrix: number[][], classes: string[], model: string) {
  const labels = classes.map((value) => escape(value));
  return `<div class="table-wrap" tabindex="0" role="region" aria-label="${model} confusion table">
    <table class="detail-table">
      <caption>${model} · predicted class by column</caption>
      <thead><tr><th scope="col">Actual class</th>${labels.map((value) => `<th scope="col">${value}</th>`).join("")}</tr></thead>
      <tbody>${matrix.map((row, i) => `<tr><th scope="row">${labels[i]}</th>${row.map((n) => `<td>${count(n)}</td>`).join("")}</tr>`).join("")}</tbody>
    </table>
  </div>`;
}

function classification(container: HTMLElement, result: Extract<Result, { task: "classification" }>, splits: Splits, run: SavedRun): Section {
  const { actual, classes, setup } = result;
  const n = classes.length;
  const labels = classes.map((value) => setup.outcome.labels?.[value] ?? value);
  const models = modelList("Logistic regression");
  const modelMetrics = models.map(({ key, name }) => ({
    name: key === "baseline" && n > 2 ? "One-vs-rest logistic regression" : name,
    ...classificationMetrics(actual, result[key], n),
  }));
  const positives = classes.map((_, index) => actual.filter((code) => code === index).length);
  const choices = classes.map((_, code) => code).sort((a, b) => labels[a].localeCompare(labels[b], undefined, { numeric: true }));
  container.innerHTML = `${resultScope(result)}
    <section class="follow">
      <div class="follow-head"><h3 id="question"></h3>
      <label class="chart-control">Class of interest <select id="positive-class">${choices.map((code) =>
    `<option value="${code}">${escape(labels[code])}</option>`).join("")}</select></label></div>
      <div class="rule"><select aria-label="Selection rule" id="rule"><option value="count">Top scores</option><option value="score">Minimum score</option></select>
      <input id="limit" type="range" min="1" max="${actual.length}" value="20" aria-label="Number of employees">
      <output for="limit" id="value"></output></div>
      <div id="bars" aria-live="polite"></div><p id="context"></p>
    </section>
    <p id="meaning" class="meaning"></p>
    <div id="metric-table"></div>
    <div class="stability" id="stability"></div>
    <div class="chart-block">
      <div class="chart-heading">
        <div><h3>Precision–recall</h3><p id="prevalence"></p></div>

      </div>
      <div class="legend">
        ${models.map(({ key, name }) => `<span><i class="line-key ${key}" aria-hidden="true"></i>${name}</span>`).join("")}
        <span><i class="line-key dotted" aria-hidden="true"></i>Class prevalence</span>
      </div>
      <canvas class="pr-chart" role="img"></canvas>
      <p class="chart-note">Each point uses a different score threshold. A higher curve gives more precision at the same recall.</p>
    </div>
    <details class="result-detail">
      <summary>Confusion tables and metric definitions</summary>
      <p>Counts use the highest-scoring class for each row. Average precision and the curve use the selected class. Accuracy and balanced accuracy cover all classes.</p>
      ${modelMetrics.map(({ confusion, name }) => confusionTable(confusion, labels, name)).join("")}
      <dl class="definitions">
        <dt>Average precision</dt><dd>Precision averaged across thresholds, weighted by gains in recall. The class’s share of the test rows gives the No model score.</dd>
        <dt>Balanced accuracy</dt><dd>Mean recall across the outcome classes. Each class gets the same weight. Assigning every row to one class gives the No model score.</dd>
        <dt>Accuracy</dt><dd>Share of test rows assigned to the correct class. Assigning every row to the largest class gives the No model score.</dd>
      </dl>
    </details>`;
  const picker = container.querySelector<HTMLSelectElement>("#positive-class")!;
  const canvas = container.querySelector("canvas")!;
  picker.value = run.selection?.code ?? String(positives.indexOf(Math.min(...positives)));
  const largestClass = Math.max(...positives) / actual.length;
  let disconnect: (() => void) | undefined;
  let metrics: Metric[] = [];
  const show = () => { container.querySelector("#stability")!.innerHTML = stability(metrics, models, splits, actual.length); };
  const slider = container.querySelector<HTMLInputElement>("#limit")!;
  const rule = container.querySelector<HTMLSelectElement>("#rule")!;
  function explore() {
    run.selection = { code: picker.value, rule: rule.value, limit: slider.value };
    const code = Number(picker.value);
    const top = rule.value === "count";
    const value = Number(slider.value);
    const leavers = setup.outcome.key === "Attrition" && classes[code] === "Yes";
    const group = leavers ? "leavers" : "rows labelled “" + labels[code] + "”";
    container.querySelector("#question")!.textContent = top
      ? `How many ${group} are in the top ${value}?`
      : `How many ${group} score at least ${value}%?`;
    container.querySelector("#value")!.textContent = String(value) + (top ? "" : "%");
    container.querySelector("#bars")!.innerHTML = models.map(model => {
      const {size,hits} = shortlist(actual, classScores(result[model.key], n, code), code,
        top ? "count" : "score", top ? value : value / 100);
      return `<div class="bar-row ${model.key}"><span>${modelLabel(model)}</span>
        <span class="track"><i style="width:${100 * hits / positives[code]}%"></i></span>
        <strong>${hits} of ${positives[code]}</strong><small><span class="false-alarms">${size - hits} false alarms</span>${top ? "" : " · " + size + " selected"}</small></div>`;
    }).join("");
    container.querySelector("#context")!.textContent = top
      ? `${leavers ? "Each model picks the " + value + " people it thinks are most likely to leave." : "Each model ranks " + actual.length + " people by its score for “" + labels[code] + "”."} Picking ${value} at random would find ${measure(value * positives[code] / actual.length)} on average. Ties follow row order.`
      : "Each model selects everyone at or above the cutoff. The same score can mean different levels of risk across models.";
    const caught = modelMetrics.map(m => m.confusion[code][code]);
    const low = Math.min(...caught), high = Math.max(...caught);
    container.querySelector("#meaning")!.textContent =
      `The table uses each model’s highest-scoring class, independent of the slider. That rule identifies ${low === high ? low : low + " to " + high} of ${positives[code]} ${group}. Always guessing “${labels[positives.indexOf(Math.max(...positives))]}” gives ${percent.format(largestClass)} accuracy.${leavers ? " It misses every leaver." : ""}`;
  }
  slider.oninput = explore;
  function configureSlider(limit?: string) {
    const top = rule.value === "count";
    slider.min = top ? "1" : "0";
    slider.max = top ? String(actual.length) : "100";
    slider.value = limit ?? (top ? "20" : "50");
    slider.setAttribute("aria-label", top ? "Number of employees" : "Minimum score in percent");
  }
  rule.onchange = () => {
    configureSlider();
    explore();
  };
  function updateClass() {
    explore();
    const code = Number(picker.value);
    const curves = models.map(({ key, name }) => ({ key, name, ...precisionRecall(actual, classScores(result[key], n, code), code) }));
    const prevalence = curves[0].prevalence;
    container.querySelector("#prevalence")!.textContent =
      `${labels[code]} · ${count(positives[code])} of ${count(actual.length)} rows (${percent.format(prevalence)})`;
    metrics = [
      { id: `ap:${classes[code]}`, name: "Average precision", scope: labels[code], direction: "higher", format: percent.format,
        values: curves.map(({ ap }) => ap), reference: { value: prevalence, note: "class share" } },
      { id: "balanced", name: "Balanced accuracy", direction: "higher", format: percent.format,
        values: modelMetrics.map(({ balanced }) => balanced), reference: { value: 1 / n, note: "any single class" } },
      { id: "accuracy", name: "Accuracy", direction: "higher", format: percent.format,
        values: modelMetrics.map(({ accuracy }) => accuracy), reference: { value: largestClass, note: "largest class" } },
    ];
    container.querySelector("#metric-table")!.innerHTML = metricTable("Model metrics on the held-out rows", metrics, models, splitValue);
    show();
    const summaries = curves.map(({ name, ap }) => `${name} ${percent.format(ap)}`).join(", ");
    canvas.setAttribute("aria-label", `Precision–recall for ${labels[code]}. Average precision ${summaries}. Reference prevalence ${percent.format(prevalence)}.`);
    disconnect?.();
    disconnect = drawPrecisionRecall(canvas, curves, prevalence);
  }
  picker.addEventListener("change", updateClass);
  if (run.selection) {
    rule.value = run.selection.rule;
    configureSlider(run.selection.limit);
  }
  updateClass();
  return { stop: () => disconnect?.(), show };
}

function regression(container: HTMLElement, result: Extract<Result, { task: "regression" }>, splits: Splits): Section {
  const { actual, setup } = result;
  const models = modelList("Linear regression");
  const modelMetrics = models.map(({ key }) => regressionMetrics(actual, result[key]));
  const unit = setup.outcome.unit ?? "dataset units";
  const predictions = models.flatMap(({ key }) => Array.from(result[key]));
  const min = Math.min(...actual, ...predictions);
  const max = Math.max(...actual, ...predictions);
  const step = 10 ** Math.floor(Math.log10(Math.max(1, max - min) / 4));
  const bounds: [number, number] = [Math.floor(min / step) * step, (Math.floor(max / step) + 1) * step];
  const rows = actual.map((value, row) => ({ value, row, maxError: Math.max(...models.map(({ key }) => Math.abs(result[key][row] - value))) }))
    .sort((a, b) => b.maxError - a.maxError).slice(0, 10);
  const metrics: Metric[] = [
    { id: "mae", name: "Mean absolute error", direction: "lower", format: measure, values: modelMetrics.map(({ mae }) => mae) },
    { id: "rmse", name: "Root mean squared error", direction: "lower", format: measure, values: modelMetrics.map(({ rmse }) => rmse) },
    { id: "r2", name: "R²", direction: "higher", format: measure, values: modelMetrics.map(({ r2 }) => r2 ?? NaN) },
  ];
  container.innerHTML = `${resultScope(result)}
    <p class="meaning">In ${escape(unit)}, Kumo missed by an average of ${measure(modelMetrics[0].mae)}, linear regression by ${measure(modelMetrics[1].mae)} and Random Forest by ${measure(modelMetrics[2].mae)}. Smaller errors are better.</p>
    ${metricTable("Model metrics on the held-out rows", metrics, models, splitValue)}
    <div class="stability" id="stability"></div>
    <div class="chart-block">
      <div class="chart-heading"><div><h3>Actual vs. predicted</h3><p>All plots use the same scale · ${escape(unit)}</p></div></div>
      <div class="scatter-grid">
        ${models.map((model) => `<figure><figcaption>${modelLabel(model)}</figcaption><canvas class="scatter-chart" role="img"></canvas></figure>`).join("")}
      </div>
      <p class="chart-note">Each mark is one test row. Predictions above the dashed line are too high. Predictions below it are too low.</p>
    </div>
    <details class="result-detail">
      <summary>Largest errors and metric definitions</summary>
      <p>Ten test rows with the largest absolute errors across the models. Values are in ${escape(unit)}.</p>
      <div class="table-wrap" tabindex="0" role="region" aria-label="Largest errors table">
        <table class="detail-table">
          <caption class="sr-only">Observed and predicted values for rows with the largest errors</caption>
          <thead><tr><th scope="col">Actual</th>${models.map(({ name }) => `<th scope="col">${name} prediction</th>`).join("")}</tr></thead>
          <tbody>${rows.map(({ value, row }) => `<tr><td>${measure(value)}</td>${models.map(({ key }) =>
      `<td>${measure(result[key][row])}</td>`).join("")}</tr>`).join("")}</tbody>
        </table>
      </div>
      <dl class="definitions">
        <dt>Mean absolute error</dt><dd>Average size of a prediction error in ${escape(unit)}.</dd>
        <dt>Root mean squared error</dt><dd>Square root of the average squared error, in ${escape(unit)}. Large misses count more.</dd>
        <dt>R²</dt><dd>One minus the ratio of squared prediction error to squared variation around the observed test mean. It can be negative and is undefined when all test outcomes are equal.</dd>
      </dl>
    </details>`;
  const canvases = container.querySelectorAll("canvas");
  const disconnect = models.map(({ key, name }, index) => {
    const canvas = canvases[index];
    canvas.setAttribute("aria-label", `${name} predicted versus actual. Mean absolute error ${measure(modelMetrics[index].mae)} ${unit}.`);
    return drawScatter(canvas, actual, result[key], bounds, key);
  });
  const show = () => { container.querySelector("#stability")!.innerHTML = stability(metrics, models, splits, actual.length); };
  show();
  return { stop: () => disconnect.forEach((stop) => stop()), show };
}

export function renderResults(container: HTMLElement, run: SavedRun): ResultsView {
  const { result, previous, scores } = run;
  const splits: Splits = { scores, running: false };
  const { stop, show } = result.task === "classification"
    ? classification(container, result, splits, run) : regression(container, result, splits);
  if (previous) {
    const before = previous.scores;
    const diff = (a: Setup, b: Setup) => a.predictors.filter(f => !b.predictors.some(g => g.key === f.key)).map(f => escape(f.name)).join(", ");
    const added = diff(result.setup, previous.setup), removed = diff(previous.setup, result.setup);
    const block = document.createElement("section");
    block.className = "change";
    container.querySelector(".result-scope")!.after(block);
    const picker = container.querySelector<HTMLSelectElement>("#positive-class");
    function compare() {
      const id = result.task === "classification" ? "ap:" + result.classes[Number(picker!.value)] : "mae";
      const format = picker ? percent.format : measure;
      const label = picker ? "Average precision for “" + escape(picker.selectedOptions[0].text) + "” ↑" : "Mean absolute error ↓";
      block.innerHTML = `<h3>What changed?</h3><p>${[removed && "Removed " + removed, added && "Added " + added].filter(Boolean).join(" · ")}</p>
        <p>${label} · Same test rows, first split</p>
        <table><thead><tr><th>Model</th><th>Previous</th><th>Now</th></tr></thead><tbody>
        ${modelList(picker ? "Logistic regression" : "Linear regression").map((model,i) =>
          `<tr><th>${modelLabel(model)}</th><td>${format(before[id][i])}</td><td><strong>${format(splits.scores[0][id][i])}</strong></td></tr>`).join("")}</tbody></table>`;
    }
    picker?.addEventListener("change", compare);
    compare();
  }
  return {
    stop,
    splitCount: () => splits.scores.length,
    addSplit(next) {
      splits.scores.push(splitScores(next));
      show();
    },
    setRunning(running) {
      splits.running = running;
      show();
    },
  };
}
