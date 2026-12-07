import assert from "node:assert/strict";
import { test } from "node:test";
import { PILLAR_COLUMNS } from "../src/bot/board-features.js";
import { DEFAULT_WEIGHTS } from "../src/bot/evaluator.js";
import { readWeightModel } from "../src/bot/weight-model.js";
import { benchmark } from "../training/benchmark.js";
import { createTrainingEnvironment } from "../training/environment.js";
import { measureTrainingEpisode } from "../training/fitness.js";
import { trainHeuristic } from "../training/genetic-algorithm.js";
import { getSeedSplits } from "../training/seeds.js";

test("fitness counts target cells and ignores the candidate's board score", () => {
    const state = createTrainingEnvironment({ seed: 467 }).observe();
    for (const x of PILLAR_COLUMNS) {
        state.board[0][x] = "t";
        state.board[4][x] = "t";
    }
    state.board[0][3] = "t";
    const metrics = { target_height: 2, success: 0, pillar_holes: 18, center_cells: 1, top_out: 1, board_score: -1000 };
    const result = measureTrainingEpisode({ state, metrics });
    assert.deepEqual(result, { fitness: -103, progress: 0.5, success: 0, topOut: 1 });
    assert.deepEqual(measureTrainingEpisode({ state, metrics: { ...metrics, board_score: 0 } }), result);
});

test("seeded evolution is repeatable, preserves elites, and keeps evaluation splits separate", () => {
    const config = { populationSize: 4, generations: 3, games: 2, validationGames: 2,
        eliteCount: 1, mutationRate: 1, maxPieces: 3 };
    const report = trainHeuristic(config);
    assert.deepEqual(trainHeuristic(config), report);
    assert.equal(report.history.length, 3);
    assert.equal(report.config.randomiser, "14-bag");
    assert.ok(report.history.at(-1).uniqueEvaluated > config.populationSize);
    let previous = report.training.manual.fitness;
    for (const generation of report.history) {
        assert.ok(generation.bestFitness >= previous);
        previous = generation.bestFitness;
    }
    const seeds = getSeedSplits();
    assert.deepEqual(report.training.seeds, seeds.train.slice(0, 2));
    assert.deepEqual(report.validation.seeds, seeds.validation.slice(0, 2));
    assert.deepEqual(Object.keys(report.weights), Object.keys(DEFAULT_WEIGHTS));
    assert.ok(Object.values(report.weights).every(weight => Number.isFinite(weight) && weight >= 0));

    const model = readWeightModel(JSON.parse(JSON.stringify(report)));
    const rows = [...benchmark({ model, seeds: report.validation.seeds })];
    assert.deepEqual(rows.map(row => row.weight_set), ["manual", "learned", "manual", "learned"]);
    assert.ok(rows.every(row => row.agent === model.agent && row.max_pieces === model.maxPieces && row.randomiser === "14-bag"));
    for (const label of ["manual", "learned"]) {
        const fitness = rows.filter(row => row.weight_set === label).reduce((sum, row) => sum + row.fitness, 0) / 2;
        assert.equal(fitness, report.validation[label].fitness);
    }
    assert.throws(() => readWeightModel({ ...report, weights: { ...report.weights, holes: -1 } }), /holes/);
});
