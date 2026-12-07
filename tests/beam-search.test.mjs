import assert from "node:assert/strict";
import { test } from "node:test";
import { chooseBeamPlacement } from "../src/bot/beam-search.js";
import { chooseGreedyPlacement } from "../src/bot/greedy-agent.js";
import { getEpisodeStatus } from "../src/bot/objective.js";
import { getSpawnPose } from "../src/bot/placement-search.js";
import { simulatePlacement } from "../src/bot/simulator.js";
import { createTrainingEnvironment } from "../training/environment.js";

test("depth one matches greedy, and planning leaves the snapshot untouched", () => {
    const state = createTrainingEnvironment({ seed: 467 }).observe();
    const original = structuredClone(state);
    for (const beamWidth of [1, 10]) {
        assert.deepEqual(chooseBeamPlacement(state, { depth: 1, beamWidth }), chooseGreedyPlacement(state));
    }
    assert.ok(chooseBeamPlacement(state));
    assert.deepEqual(state, original);
    assert.equal(chooseBeamPlacement({ ...state, ended: true }), null);
    assert.throws(() => chooseBeamPlacement(state, { depth: 0 }), /depth/);
    assert.throws(() => chooseBeamPlacement(state, { beamWidth: 1.5 }), /beamWidth/);
});

test("beam finds a two-placement win that needs a held piece", () => {
    const state = createTrainingEnvironment({ seed: 467 }).observe();
    state.current = getSpawnPose("o", state.rules.kickTable);
    state.next = ["i", "l", "z"];
    state.hold = "o";
    for (let y = 0; y < 4; y++) {
        for (const x of [0, 1, 2, 7, 8, 9]) {
            if (y < 2 || x === 2 || x === 9) state.board[y][x] = "t";
        }
    }

    const options = {
        depth: 2,
        beamWidth: 50,
        maxPieces: 2,
        weights: { height: 0, balance: 0, roughness: 0, holes: 0, center: 0 },
    };
    const greedy = chooseGreedyPlacement(state, options);
    assert.deepEqual(chooseBeamPlacement(state, { ...options, beamWidth: 1 }), greedy);
    const first = chooseBeamPlacement(state, options);
    assert.notDeepEqual(first.cells, greedy.cells);
    const afterFirst = simulatePlacement(state, first);
    const second = chooseBeamPlacement(afterFirst, options);
    assert.ok(second.useHold);
    assert.equal(getEpisodeStatus(simulatePlacement(afterFirst, second), options), "success");
});

test("short previews bound lookahead and never require future bag draws", () => {
    const state = createTrainingEnvironment({ seed: 8386 }).observe();
    state.next = state.next.slice(0, 2);
    assert.equal(state.hold, null);
    assert.deepEqual(chooseBeamPlacement(state, { depth: 10 }), chooseGreedyPlacement(state));
    state.current = null;
    state.next = [];
    assert.equal(chooseBeamPlacement(state), null);
});
