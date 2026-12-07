import assert from "node:assert/strict";
import { test } from "node:test";
import { createTrainingEnvironment } from "../training/environment.js";
import { NEURAL_ENCODING, NEURAL_LAYER_SIZES, encodeNeuralState } from "../src/bot/neural-encoding.js";
import { readBotModel } from "../src/bot/neural-model.js";
import { DEFAULT_WEIGHTS, evaluateState } from "../src/bot/evaluator.js";
import { benchmark } from "../training/benchmark.js";

function fixtureModel() {
    const sizes = NEURAL_LAYER_SIZES;
    const layers = sizes.slice(1).map((size, i) => ({
        weights: Array(sizes[i] * size).fill(0), bias: Array(size).fill(0),
    }));
    layers[0].weights[0] = 2;
    layers[0].bias[0] = -1;
    layers[1].weights[0] = 3;
    layers[2].weights[0] = 4;
    layers[2].bias[0] = -2;
    return { version: 1, kind: "neural", encoding: NEURAL_ENCODING, sizes, layers,
        teacher: { agent: "beam", weights: DEFAULT_WEIGHTS, targetHeight: 4, maxPieces: 30,
            depth: 2, beamWidth: 10, randomiser: "14-bag" } };
}

test("encoder includes hidden rows and budget, and pads unseen preview slots", () => {
    const state = createTrainingEnvironment({ seed: 467 }).observe();
    state.board[25][3] = "t";
    state.next = ["i"];
    state.stats.pieces = 15;
    const input = encodeNeuralState(state, { targetHeight: 8, maxPieces: 30 });
    assert.equal(input.length, 453);
    assert.equal(input[253], 1);
    assert.equal(input[407], 1);
    assert.ok(input.slice(414, 449).every(value => value === 0));
    assert.deepEqual(Array.from(input.slice(-4)), [1, 1, Math.fround(0.4), 0.5]);
});

test("neural regression uses ReLU and a linear output while preserving terminal priority", () => {
    const report = fixtureModel();
    const model = readBotModel(report);
    const state = createTrainingEnvironment({ seed: 467 }).observe();
    assert.equal(model.neuralScore(state), -2);
    state.board[0][0] = "i";
    assert.equal(evaluateState(state, model).score, 10);
    for (const x of [0, 1, 2, 7, 8, 9]) {
        for (let y = 0; y < 4; y++) state.board[y][x] = "o";
    }
    assert.equal(evaluateState(state, model).status, "success");
    assert.equal(evaluateState(state, model).score, 0);
    assert.throws(() => readBotModel({ ...report, encoding: "wrong" }), /encoding/);
});

test("neural benchmark evaluates the teacher without the student's scorer", () => {
    const model = readBotModel(fixtureModel());
    let calls = 0;
    model.neuralScore = () => { calls++; return 0; };
    const matches = benchmark({ seeds: [467], model, maxPieces: 2 });
    assert.equal(matches.next().value.weight_set, "teacher");
    assert.equal(calls, 0);
    const student = matches.next().value;
    assert.equal(student.weight_set, "neural");
    assert.equal(student.agent, "greedy");
    assert.ok(calls > 0);
});
