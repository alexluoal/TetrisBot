import assert from "node:assert/strict";
import { test } from "node:test";
import { inspectConstruction, PILLAR_COLUMNS } from "../src/bot/board-features.js";
import { CONSTRUCTION_WEIGHTS, evaluateState, explainBoard, STRUCTURAL_WEIGHTS } from "../src/bot/evaluator.js";
import { CONSTRUCTION_OBJECTIVE, getEpisodeStatus, isComboReady } from "../src/bot/objective.js";
import { readWeightModel } from "../src/bot/weight-model.js";
import { createTrainingEnvironment } from "../training/environment.js";
import { measureBoardUtility } from "../training/fitness.js";
import { trainHeuristic } from "../training/genetic-algorithm.js";

const objective = { objectiveVersion: CONSTRUCTION_OBJECTIVE, targetHeight: 4, maxPieces: 30 };

function position(pillarHeight, centerRow) {
    const state = createTrainingEnvironment({ seed: 467 }).observe();
    for (let y = 0; y < pillarHeight; y++) {
        for (const x of PILLAR_COLUMNS) state.board[y][x] = "t";
    }
    if (centerRow !== undefined) {
        for (let y = centerRow; y < centerRow + 2; y++) {
            for (const x of [4, 5]) state.board[y][x] = "o";
        }
    }
    return state;
}

test("construction rewards complete rows and distinguishes low center cells from suspended center cells", () => {
    const floor = position(3, 0);
    const suspended = position(3, 2);
    const a = inspectConstruction(floor.board);
    const b = inspectConstruction(suspended.board);
    assert.equal(a.completedHeight, 3);
    assert.equal(a.filledTargetCells, 18);
    assert.equal(a.center, b.center);
    assert.equal(a.centerWeighted, 10);
    assert.equal(b.centerWeighted, 50);
    assert.equal(a.overhang, 0);
    assert.equal(b.overhang, 4);
    const safe = explainBoard(floor.board, undefined, 4, CONSTRUCTION_OBJECTIVE);
    const risky = explainBoard(suspended.board, undefined, 4, CONSTRUCTION_OBJECTIVE);
    assert.equal(safe.contributions.completed, 30);
    assert.equal(safe.contributions.progress, 18);
    assert.equal(risky.structural, -80);
    assert.ok(safe.heuristic > risky.heuristic);
});

test("construction accepts a supported low center piece and still reports an exact combo-ready setup separately", () => {
    const floor = position(4, 0);
    assert.equal(getEpisodeStatus(floor, objective), "success");
    assert.equal(getEpisodeStatus(floor), "in_progress");
    assert.equal(isComboReady(inspectConstruction(floor.board), 4), false);
    assert.equal(isComboReady(inspectConstruction(position(4).board), 4), true);
    assert.equal(getEpisodeStatus(position(4, 1), objective), "in_progress");
    const tall = position(4);
    for (let y = 4; y < 7; y++) for (const x of [0, 1, 2]) tall.board[y][x] = "t";
    assert.equal(inspectConstruction(tall.board).balancePenalty, 1);
    assert.equal(getEpisodeStatus(tall, objective), "in_progress");
    tall.board[6].fill(null);
    assert.equal(inspectConstruction(tall.board).balancePenalty, 0);
    assert.equal(getEpisodeStatus(tall, objective), "success");
    assert.equal(getEpisodeStatus({ ...floor, ended: true }, objective), "game_over");
});

test("fixed damage penalties survive weight overrides and extreme residual outputs", () => {
    const state = position(3, 2);
    state.board[1][0] = null;
    const options = { ...objective, weights: { holes: 0, overhang: 0 }, correctionLimit: 9 };
    const terms = explainBoard(state.board, options.weights, 4, CONSTRUCTION_OBJECTIVE);
    const ga = evaluateState(state, options);
    assert.equal(terms.structural, -110);
    assert.equal(ga.score, terms.heuristic);
    assert.equal(evaluateState(state, { ...options, residualScore: () => 1e9, alpha: 0.5 }).score, ga.score + 4.5);
    assert.equal(evaluateState(state, { ...options, residualScore: () => -1e9 }).score, ga.score - 9);
    assert.equal(evaluateState(state, { ...options, residualScore: () => { throw Error("unexpected"); }, alpha: 0 }).score, ga.score);
});

test("fixed utility prioritizes terminal success and exposes the strategic rollout target", () => {
    const safe = position(4, 0);
    const overhang = position(4, 2);
    const utility = (state, success, topOut = 0) => measureBoardUtility(state.board, 4, {
        success, topOut, objectiveVersion: CONSTRUCTION_OBJECTIVE,
    });
    assert.ok(utility(safe, 1).fitness > utility(safe, 0).fitness);
    assert.ok(utility(overhang, 0).fitness < utility(safe, 0).fitness);
    assert.ok(utility(safe, 0, 1).fitness < utility(overhang, 0).fitness);
    assert.ok(utility(overhang, 0).strategicUtility > utility(overhang, 0).fitness);
});

test("construction GA keeps structure weights fixed while training strategic weights", () => {
    const report = trainHeuristic({ ...objective, maxPieces: 2, populationSize: 3, generations: 2,
        games: 1, validationGames: 1, eliteCount: 2, mutationRate: 1 });
    for (const { weights } of report.selection.trials) {
        assert.equal(weights.holes, STRUCTURAL_WEIGHTS.holes);
        assert.equal(weights.overhang, STRUCTURAL_WEIGHTS.overhang);
        assert.deepEqual(Object.keys(weights).sort(), Object.keys(CONSTRUCTION_WEIGHTS).sort());
    }
    assert.throws(() => readWeightModel({ ...report, weights: { ...report.weights, holes: 0 } }), /fixed structural/);
});
