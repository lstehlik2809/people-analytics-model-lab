import type { Result, Setup } from "./analysis.ts";
import { splitScores, type SplitScores } from "./metrics.ts";

export type SavedRun = {
  result: Result;
  example: boolean;
  scores: SplitScores[];
  previous?: { setup: Setup; scores: SplitScores };
  selection?: { code: string; rule: string; limit: string };
};

export function sameInputs(a: Setup, b: Setup) {
  return a.task === b.task && a.outcome.key === b.outcome.key &&
    a.predictors.length === b.predictors.length &&
    a.predictors.every(({ key }, i) => key === b.predictors[i].key);
}

// Keep one run per outcome. Restoring a view must not count as another run.
export class RunHistory {
  private runs = new Map<string, SavedRun>();

  get(setup: Setup) {
    return this.runs.get(setup.outcome.key);
  }

  record(result: Result, example = false) {
    const last = this.get(result.setup);
    const run: SavedRun = { result, example, scores: [splitScores(result)] };
    if (last && !sameInputs(last.result.setup, result.setup)) {
      run.previous = { setup: last.result.setup, scores: last.scores[0] };
    }
    this.runs.set(result.setup.outcome.key, run);
    return run;
  }

  clear() {
    this.runs.clear();
  }
}
