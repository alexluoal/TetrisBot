import assert from "node:assert/strict";
import { test } from "node:test";
import { benchmark } from "../training/benchmark.js";
import { createTrainingEnvironment } from "../training/environment.js";
import { runEpisode } from "../training/run-episode.js";
import { getSeedSplits } from "../training/seeds.js";
import { simulatePlacement } from "../src/bot/simulator.js";

test("hypothetical moves consume previews and actual steps refill them", () => {
    const environment = createTrainingEnvironment({ seed: 467 });
    const state = environment.observe();
    const move = environment.getReachablePlacements().find(placement => placement.useHold);
    const prediction = simulatePlacement(state, move);
    assert.deepEqual(prediction.next, state.next.slice(2));
    assert.deepEqual(environment.observe(), state);

    const actual = environment.step(move);
    assert.equal(actual.hold, state.current.name);
    assert.equal(actual.current.name, state.next[1]);
    assert.equal(actual.next.length, 5);
    assert.deepEqual(actual.next.slice(0, 3), prediction.next);
    assert.deepEqual(actual.board, prediction.board);
    actual.board[0].fill("G");
    actual.next.length = 0;
    assert.deepEqual(environment.observe().board, prediction.board);
    assert.equal(environment.observe().next.length, 5);
});

test("episodes repeat the same moves for a seed and provide metrics and paired comparisons", () => {
    for (const agent of ["greedy", "random"]) {
        const first = runEpisode({ seed: 467, agent, maxPieces: 8 });
        const second = runEpisode({ seed: 467, agent, maxPieces: 8 });
        assert.deepEqual(first.state, second.state);
        const { mean_decision_ms: time, ...metrics } = first.metrics;
        const { mean_decision_ms: secondTime, ...secondMetrics } = second.metrics;
        assert.deepEqual(metrics, secondMetrics);
        assert.ok(time >= 0);
        assert.ok(secondTime >= 0);
        assert.equal(metrics.pieces_placed, 8);
        assert.equal(metrics.status, "piece_limit");
    }

    const paired = [...benchmark({ agents: ["greedy", "random"], seeds: [467, 8386], targetHeight: 8, maxPieces: 1 })];
    assert.deepEqual(paired.map(row => [row.seed, row.agent]), [[467, "greedy"], [467, "random"], [8386, "greedy"], [8386, "random"]]);
    assert.ok(paired.every(row => row.target_height === 8 && row.pieces_placed === 1));

    const lookahead = [...benchmark({ agents: ["greedy", "beam"], seeds: [467], depth: 1, beamWidth: 5, maxPieces: 3 })];
    assert.deepEqual(lookahead.map(row => [row.search_depth, row.beam_width]), [[1, null], [1, 5]]);
    assert.equal(lookahead[0].board_score, lookahead[1].board_score);
});

test("seed splits are stable and disjoint", () => {
    const splits = getSeedSplits();
    assert.deepEqual(splits, getSeedSplits());
    assert.deepEqual(Object.values(splits).map(split => split.length), [700, 150, 150]);
    assert.equal(new Set(Object.values(splits).flat()).size, 1000);
});
