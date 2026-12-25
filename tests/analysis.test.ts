import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { prepareAnalysis } from "../src/analysis.ts";
import { designMatrix, linearRegression, logisticRegression } from "../src/baseline.ts";
import { fields, parseData, splitRows, type Field } from "../src/data.ts";
import { forestClassification, forestRegression } from "../src/forest.ts";
import { RunHistory } from "../src/history.ts";
import { classProbabilities, regressionOutputs, type FeatureColumn } from "../src/kumo/preprocess.ts";
import { shortlist, acrossSplits, classificationMetrics, precisionRecall, regressionMetrics, splitScores } from "../src/metrics.ts";

const rows = parseData(readFileSync(new URL("../public/data/ibm-hr-attrition.csv", import.meta.url), "utf8"));
const getField = (key: string): Field => fields.find((field) => field.key === key)!;

test("every eligible outcome retains all employee rows with disjoint, repeatable splits", () => {
  assert.equal(rows.length, 1470);
  assert.equal(new Set(rows.map(({ EmployeeNumber }) => EmployeeNumber)).size, 1470);
  assert.equal(fields.length, 31);
  for (const outcome of fields) {
    const task = outcome.kind === "categorical" ? "classification" : "regression";
    const split = splitRows(rows, outcome, task);
    const { train, test } = split;
    assert.deepEqual(split, splitRows(rows, outcome, task));
    assert.equal(train.length + test.length, 1470);
    assert.equal(new Set([...train, ...test]).size, 1470);
    assert.ok(test.length >= 290 && test.length <= 298);
    if (task === "classification") {
      const all = new Set(rows.map((row) => row[outcome.key]));
      assert.deepEqual(new Set(train.map((index) => rows[index][outcome.key])), all);
      assert.deepEqual(new Set(test.map((index) => rows[index][outcome.key])), all);
    }
  }
});

test("repeated splits are repeatable, stratified, and differ from the displayed split", () => {
  const outcome = getField("Attrition");
  assert.deepEqual(splitRows(rows, outcome, "classification", 0), splitRows(rows, outcome, "classification"));
  const tests = Array.from({ length: 10 }, (_, repeat) => {
    const split = splitRows(rows, outcome, "classification", repeat);
    assert.deepEqual(split, splitRows(rows, outcome, "classification", repeat));
    assert.equal(new Set([...split.train, ...split.test]).size, 1470);
    assert.equal(split.test.filter((index) => rows[index].Attrition === "Yes").length, 47);
    return new Set(split.test);
  });
  for (let a = 0; a < tests.length; a++) {
    for (let b = a + 1; b < tests.length; b++) {
      const shared = [...tests[a]].filter((index) => tests[b].has(index)).length;
      // Independent 20% samples share about 59 of 294 rows.
      assert.ok(shared > 30 && shared < 95, `repeats ${a} and ${b} share ${shared} test rows`);
    }
  }
  const regression = splitRows(rows, getField("MonthlyIncome"), "regression", 3);
  assert.notDeepEqual(regression, splitRows(rows, getField("MonthlyIncome"), "regression"));
  assert.equal(regression.test.length, 294);
});

test("split scores are keyed by class value and summarized per model across splits", () => {
  const setup = { task: "classification" as const, outcome: getField("Attrition"), predictors: [getField("Age")] };
  const base = { setup, task: "classification" as const, trainCount: 4, testCount: 4 };
  const miss = [1, 0, 1, 0, 1, 0, 1, 0];
  const hit = [1, 0, 1, 0, 1, 0, 0, 1];
  const first = splitScores({
    ...base, classes: ["No", "Yes"], actual: [0, 0, 0, 1],
    kumo: Float32Array.from(hit), baseline: Float64Array.from(miss), forest: Float64Array.from(miss),
  });
  assert.deepEqual(first, { balanced: [1, 0.5, 0.5], accuracy: [1, 0.75, 0.75], "ap:No": [1, 0.75, 0.75], "ap:Yes": [1, 0.25, 0.25] });
  // The second split meets "Yes" first, so its class codes are reversed.
  const flip = (scores: number[]) => scores.map((_, index) => scores[index ^ 1]);
  const second = splitScores({
    ...base, classes: ["Yes", "No"], actual: [1, 1, 1, 0],
    kumo: Float32Array.from(flip(miss)), baseline: Float64Array.from(flip(hit)), forest: Float64Array.from(flip(miss)),
  });
  assert.deepEqual(second["ap:Yes"], [0.25, 1, 0.25]);
  assert.deepEqual(acrossSplits([first, second], "ap:Yes", "higher"), [
    { mean: 0.625, min: 0.25, max: 1, best: 1 },
    { mean: 0.625, min: 0.25, max: 1, best: 1 },
    { mean: 0.25, min: 0.25, max: 0.25, best: 0 },
  ]);
  const errors = acrossSplits([{ mae: [2, 2, 3] }, { mae: [4, 1, 3] }], "mae", "lower");
  assert.deepEqual(errors.map(({ best }) => best), [1, 2, 0]);
  const numeric = splitScores({
    setup: { ...setup, task: "regression" }, task: "regression", trainCount: 3, testCount: 3, actual: [0, 2, 4],
    kumo: Float64Array.of(1, 2, 1), baseline: Float64Array.of(0, 2, 4), forest: Float64Array.of(1, 2, 1),
  });
  assert.deepEqual(numeric, { mae: [4 / 3, 0, 4 / 3], rmse: [Math.sqrt(10 / 3), 0, Math.sqrt(10 / 3)], r2: [-0.25, 1, -0.25] });
});

test("preparation uses all selected predictors and keeps targets out of query tensors", () => {
  const outcome = getField("JobRole");
  const predictors = fields.filter((field) => field.key !== outcome.key);
  const { train, test, prepared, features, targets } = prepareAnalysis(rows, { task: "classification", outcome, predictors });
  assert.equal(features.length, 30);
  assert.equal(prepared.columns, features.length);
  assert.equal(prepared.x.length, rows.length * prepared.columns);
  assert.equal(prepared.classes?.length, 9);
  assert.deepEqual([...prepared.yContext].map((code) => prepared.classes![code]), train.map((index) => rows[index].JobRole));
  assert.equal(prepared.yContext.length + test.length, rows.length);
  assert.equal(targets, null);
  assert.throws(() => prepareAnalysis(rows, { task: "classification", outcome, predictors: [outcome] }), /at least one predictor/);
  assert.throws(() => prepareAnalysis(rows, { task: "classification", outcome, predictors: [] }), /at least one predictor/);
});

test("altering regression test labels has no effect on prepared model inputs", () => {
  const outcome = getField("MonthlyIncome");
  const setup = { task: "regression" as const, outcome, predictors: [getField("Age"), getField("JobRole")] };
  const first = prepareAnalysis(rows, setup);
  const changedRows = [...rows];
  for (const index of first.test) changedRows[index] = { ...changedRows[index], MonthlyIncome: "99999999" };
  const second = prepareAnalysis(changedRows, setup);
  assert.deepEqual(second, first);
});

test("baseline design uses context statistics and fitted regression tolerates collinearity", () => {
  const features: FeatureColumn[] = [
    { name: "value", kind: "numerical", values: [0, 1, 2, 10] },
    { name: "same value", kind: "numerical", values: [0, 1, 2, 10] },
    { name: "category", kind: "categorical", values: ["a", "b", "b", "new"] },
  ];
  const matrix = designMatrix(features, 3, 4);
  assert.ok(Math.abs(matrix[3][1] - 9 / Math.sqrt(2 / 3)) < 1e-9);
  assert.equal(matrix[3][3], 0);
  assert.ok(Math.abs(linearRegression(matrix, [3, 5, 7])[0] - 23) < 1e-5);
});

test("binary and one-vs-rest logistic predict held-out examples with normalized scores", () => {
  const binary = designMatrix([{ name: "x", kind: "numerical", values: [-2, -1, 1, 2, -3, 3] }], 4, 6);
  const binaryScores = logisticRegression(binary, Int32Array.of(0, 0, 1, 1), 2);
  assert.ok(binaryScores[0] > 0.9 && binaryScores[3] > 0.9);
  assert.equal(binaryScores[0] + binaryScores[1], 1);
  const multiclass = designMatrix([{ name: "x", kind: "categorical", values: ["a", "a", "b", "b", "c", "c", "b"] }], 6, 7);
  const scores = logisticRegression(multiclass, Int32Array.of(0, 0, 1, 1, 2, 2), 3);
  assert.ok(scores[1] > 0.9);
  assert.ok(Math.abs(scores.reduce((sum, score) => sum + score, 0) - 1) < 1e-12);
});

test("Random Forest classification returns deterministic multiclass probabilities in class order", () => {
  const targets = Int32Array.from({ length: 60 }, (_, row) => Math.floor(row / 20));
  const train = Array.from(targets, (label, row) => label * 10 + row % 20 / 100);
  const feature: FeatureColumn = { name: "x", kind: "numerical", values: [...train, 20.1, 0.1, 10.1] };
  const matrix = designMatrix([feature], targets.length, feature.values.length);
  const probabilities = forestClassification(matrix, targets, 3);
  assert.deepEqual(probabilities, forestClassification(matrix, targets, 3));
  assert.equal(probabilities.length, 9);
  for (const [row, expectedClass] of [2, 0, 1].entries()) {
    const scores = probabilities.slice(row * 3, (row + 1) * 3);
    assert.ok(Math.abs(scores.reduce((sum, score) => sum + score, 0) - 1) < 1e-12);
    assert.ok(scores.every((score) => score >= 0 && score <= 1));
    assert.ok(scores[expectedClass] > 0.9);
  }
});

test("Random Forest averages mixed-leaf class proportions even when no split is possible", () => {
  const matrix = [0, 1, 2, 0, 2].map((value) => Float64Array.of(1, value));
  const scores = forestClassification(matrix, Int32Array.of(0, 0, 2), 3);
  // The seeded 200 bootstraps draw class 2 in 198 of 600 samples but give it only 45 majorities.
  const expected = [0.67, 0, 0.33, 0.67, 0, 0.33];
  assert.equal(scores.length, expected.length);
  expected.forEach((value, index) => assert.ok(Math.abs(scores[index] - value) < 1e-12));
});

test("Random Forest searches past constant candidates and can split on a new feature in a child", () => {
  const patterns = [
    Float64Array.of(1, 0, 0, 0, 0),
    Float64Array.of(1, 0, 1, 0, 0),
    Float64Array.of(1, 1, 0, 0, 0),
    Float64Array.of(1, 1, 1, 0, 0),
  ];
  const train = Array.from({ length: 120 }, (_, row) => patterns[row % patterns.length]);
  const targets = Int32Array.from(train, (row) => row[1] * row[2]);
  const scores = forestClassification([...train, ...patterns], targets, 2);
  assert.equal(scores.length, 8);
  for (const [row, expectedClass] of [0, 0, 0, 1].entries()) {
    assert.ok(scores[row * 2 + expectedClass] > 0.99);
  }
});

test("Random Forest regression uses all selected predictors and learns from training rows only", () => {
  const targets = Float64Array.from({ length: 40 }, (_, row) => row < 20 ? 4 : 20);
  const train = Array.from(targets, (target, row) => target + row % 20 / 100);
  const predictor: FeatureColumn = { name: "x", kind: "numerical", values: [...train, 4.1, 20.1] };
  const noise = [3, 5, 7].map((period): FeatureColumn => ({
    name: `noise-${period}`, kind: "numerical", values: Array.from(predictor.values, (_, row) => row % period),
  }));
  const matrix = designMatrix([predictor, ...noise], targets.length, predictor.values.length);
  const predictions = forestRegression(matrix, targets);
  assert.deepEqual([...predictions], [4, 20]);
  const extended = forestRegression([...matrix, Float64Array.of(1, 99999, 0, 0, 0)], targets);
  assert.deepEqual(extended.slice(0, 2), predictions);
});

test("Random Forest keeps pure targets and stops when children would be too small", () => {
  const matrix = [0, 1, 2, 3, 0, 3].map((value) => Float64Array.of(1, value));
  assert.deepEqual([...forestClassification(matrix, Int32Array.of(1, 1, 1, 1), 3)], [0, 1, 0, 0, 1, 0]);
  assert.deepEqual([...forestRegression(matrix, Float64Array.of(7, 7, 7, 7))], [7, 7]);
  const short = forestRegression(matrix, Float64Array.of(4, 4, 20, 20));
  assert.equal(short[0], short[1]);
  assert.ok(short[0] > 4 && short[0] < 20);
  const constant = Array.from({ length: 10 }, () => Float64Array.of(1, 4));
  const constantScores = forestRegression([...constant, Float64Array.of(1, 0), Float64Array.of(1, 2)],
    Float64Array.from({ length: constant.length }, (_, row) => row));
  assert.equal(constantScores[0], constantScores[1]);
  assert.ok(constantScores[0] > 0 && constantScores[0] < 9);
});

test("precision–recall handles ties and metrics match hand calculations", () => {
  const curve = precisionRecall([1, 0, 1, 0], [0.9, 0.9, 0.8, 0.1], 1);
  assert.deepEqual(curve.points, [{ x: 0, y: 1 }, { x: 0.5, y: 0.5 }, { x: 1, y: 2 / 3 }, { x: 1, y: 0.5 }]);
  assert.equal(curve.prevalence, 0.5);
  assert.ok(Math.abs(curve.ap - 7 / 12) < 1e-12);
  assert.deepEqual(classificationMetrics([0, 0, 0, 1], [1, 0, 1, 0, 1, 0, 1, 0], 2),
    { accuracy: 0.75, balanced: 0.5, confusion: [[3, 0], [1, 0]] });
  assert.deepEqual(regressionMetrics([0, 2, 4], [1, 2, 1]), { mae: 4 / 3, rmse: Math.sqrt(10 / 3), r2: -0.25 });
  assert.equal(regressionMetrics([2, 2], [1, 2]).r2, null);
});

test("Kumo decoding respects active class columns and reverses target standardization", () => {
  assert.deepEqual([...classProbabilities(Float32Array.of(3, 3, NaN, 0, 0, NaN), 2, 2)], [0.5, 0.5, 0.5, 0.5]);
  const { point, quantiles } = regressionOutputs(Float32Array.of(2, 0, 4, -2, 2, 0), 2, { mean: 10, scale: 2 });
  assert.deepEqual([...point], [14, 10]);
  assert.deepEqual([...quantiles], [10, 14, 18, 6, 10, 14]);
});

test("capacity breaks ties in row order, score cutoff includes all ties", () => {
  const actual = [0,1,1,0], scores = [.5,.8,.5,.1];
  assert.deepEqual(shortlist(actual,scores,1,"count",2), {size:2,hits:1});
  assert.deepEqual(shortlist(actual,scores,1,"score",.5), {size:3,hits:2});
  assert.deepEqual(shortlist(actual,scores,1,"score",1), {size:0,hits:0});
});

test("returning to an outcome keeps its first-split comparison and completed repeats until reset", () => {
  const history = new RunHistory();
  const initial = JSON.parse(readFileSync("src/classification.json", "utf8"));
  const other = JSON.parse(readFileSync("src/regression.json", "utf8"));
  const first = history.record(initial, true);
  first.scores.push(splitScores(initial));
  const changed = structuredClone(initial);
  changed.setup.predictors = changed.setup.predictors.filter((field: Field) => field.key !== "OverTime");
  const current = history.record(changed);
  assert.equal(current.scores.length, 1);
  current.scores.push(splitScores(changed));
  history.record(other, true);
  const restored = history.get(changed.setup)!;
  assert.equal(restored.previous?.scores, first.scores[0]);
  assert.equal(restored.previous?.setup, initial.setup);
  assert.equal(restored.scores.length, 2);
  assert.equal(restored.example, false);
  assert.equal(history.get(other.setup)?.previous, undefined);
  history.clear();
  assert.equal(history.get(changed.setup), undefined);
  assert.equal(history.get(other.setup), undefined);
});

for (const mode of ["classification", "regression"]) {
  test("example uses the default held-out rows for " + mode, () => {
    const saved = JSON.parse(readFileSync("src/" + mode + ".json", "utf8"));
    const data = parseData(readFileSync("public/data/ibm-hr-attrition.csv", "utf8"));
    const {test: rows} = splitRows(data,saved.setup.outcome,saved.task);
    assert.deepEqual(saved.actual,rows.map(i => mode === "classification"
      ? saved.classes.indexOf(data[i][saved.setup.outcome.key]) : Number(data[i][saved.setup.outcome.key])));
    assert.ok(Object.values(splitScores(saved)).flat().every(Number.isFinite));
    if (mode === "classification") {
      const code = saved.classes.indexOf("Yes");
      assert.deepEqual([saved.kumo,saved.baseline,saved.forest].map(scores =>
        shortlist(saved.actual, scores.filter((_:number,i:number)=>i%2===code),code,"count",20).hits),[11,10,12]);
    }
  });
}
