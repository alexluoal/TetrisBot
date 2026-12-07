import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { chooseBeamPlacement } from "../src/bot/beam-search.js";
import { evaluateState } from "../src/bot/evaluator.js";
import { readBotModel } from "../src/bot/neural-model.js";
import { simulatePlacement } from "../src/bot/simulator.js";
import { createTrainingEnvironment } from "../training/environment.js";
import { measureTrainingEpisode } from "../training/fitness.js";
import { rollout, sampleBagTail } from "../training/rollout.js";
import { runEpisode } from "../training/run-episode.js";

const teacher = { targetHeight: 4, maxPieces: 30 };

test("rollouts preserve observed pieces and sample only the remainder of the 14-bag", () => {
    const prefix = [..."iijjllooss"];
    const tail = sampleBagTail(prefix, 123, 18);
    assert.deepEqual([...prefix, ...tail.slice(0, 4)].sort(), [..."iijjlloossttzz"]);
    assert.deepEqual(tail.slice(4).sort(), [..."iijjlloossttzz"]);
    assert.deepEqual(sampleBagTail(prefix, 123, 18), tail);
    assert.throws(() => sampleBagTail(["i", "i", "i"], 123, 1), /14-bag/);

    const env = createTrainingEnvironment({ seed: 467 });
    const start = env.observe();
    const after = simulatePlacement(start, env.getReachablePlacements().find(move => move.useHold));
    const before = structuredClone(after);
    let observed;
    rollout(after, [start.current.name, ...start.next], 123, state => {
        observed = state.next;
        return null;
    }, teacher, 2);
    assert.deepEqual(observed.slice(0, after.next.length), after.next);
    assert.equal(observed.length, 5);
    assert.deepEqual(after, before);
});

test("alpha zero gives the exact GA ranking and skips network inference", () => {
    const state = createTrainingEnvironment({ seed: 467 }).observe();
    const options = { ...teacher, depth: 2, beamWidth: 3 };
    const original = chooseBeamPlacement(state, options);
    const after = simulatePlacement(state, original);
    const residualScore = () => { throw Error("Network should be skipped"); };
    assert.deepEqual(chooseBeamPlacement(state, { ...options, residualScore, alpha: 0 }), original);
    assert.deepEqual(evaluateState(after, { ...options, residualScore, alpha: 0 }), evaluateState(after, options));
    assert.equal(evaluateState(after, { ...options, residualScore: () => 20, alpha: 0.25 }).score,
        evaluateState(after, options).score + 5);
    const ended = { ...after, ended: true };
    assert.deepEqual(evaluateState(ended, { ...options, residualScore, alpha: 1 }), evaluateState(ended, options));
});

test("rollout exploration is seeded and uses only placements from the visible state", () => {
    const env = createTrainingEnvironment({ seed: 467 });
    const state = env.observe();
    const seen = [state.current.name, ...state.next];
    const placements = env.getReachablePlacements();
    const choose = () => { throw Error("The rollout should explore"); };
    const explore = () => {
        const result = rollout(state, seen, 123, choose, teacher, 1, {
            exploration: 1,
            enumeratePlacements: observed => {
                assert.deepEqual(observed.next, state.next);
                return placements;
            },
        });
        assert.ok(Number.isFinite(result.fitness));
        return result;
    };
    assert.deepEqual(explore(), explore());
});

test("the GA teacher can reach an exact four-row setup under the fixed utility", () => {
    const report = JSON.parse(readFileSync(new URL("../models/beam-weights.json", import.meta.url), "utf8"));
    const model = readBotModel(report);
    const episode = runEpisode({ ...model, seed: 407187828 });
    assert.equal(episode.metrics.pieces_to_complete, 6);
    assert.deepEqual(measureTrainingEpisode(episode), { fitness: 120, progress: 1, success: 1, topOut: 0 });
});

test("the exported residual model loads with its frozen GA baseline", () => {
    const load = name => JSON.parse(readFileSync(new URL(`../models/${name}.json`, import.meta.url), "utf8"));
    const report = load("residual-model");
    const model = readBotModel(report);
    assert.deepEqual(model.weights, load("beam-weights").weights);
    assert.ok(report.training.seeds.every(seed => !report.validation.seeds.includes(seed)));
    const state = createTrainingEnvironment({ seed: 467 }).observe();
    assert.ok(Number.isFinite(model.residualScore(state, model)));
});
