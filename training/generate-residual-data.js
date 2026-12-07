import { createWriteStream, readFileSync } from "node:fs";
import { once } from "node:events";
import { finished } from "node:stream/promises";
import { parseArgs } from "node:util";
import { readWeightModel } from "../src/bot/weight-model.js";
import { readBotModel, validateAlpha } from "../src/bot/neural-model.js";
import { NEURAL_ENCODING, NEURAL_LAYER_SIZES, encodeNeuralState } from "../src/bot/neural-encoding.js";
import { createAgent } from "../src/bot/agents.js";
import { DEFAULT_CORRECTION_LIMIT, explainBoard } from "../src/bot/evaluator.js";
import { simulatePlacement } from "../src/bot/simulator.js";
import { CONSTRUCTION_OBJECTIVE, isTerminal } from "../src/bot/objective.js";
import { getReachablePlacements } from "../src/bot/placement-search.js";
import { RNG } from "../src/mechanics/piece-bag.js";
import { createTrainingEnvironment } from "./environment.js";
import { rollout } from "./rollout.js";
import { getSeedSplits } from "./seeds.js";

function cachePlacements() {
    const limit = 1024;
    const cache = new Map();
    return state => {
        if (state.ended || !state.current || state.phase === "clearing" || state.phase === "spawning") return [];
        // Reachability depends on occupancy and the current and hold poses, not the rest of the preview.
        const { current, hold, canHold, next, rules } = state;
        const held = canHold && rules.allowHold ? hold ?? next[0] : null;
        const board = state.board.map(row => row.map(cell => cell === null ? "0" : "1").join("")).join("");
        const key = `${rules.kickTable}:${current.name}:${current.location}:${current.rotation}:${held}:${board}`;
        if (cache.has(key)) return cache.get(key);
        const placements = getReachablePlacements(state);
        if (cache.size === limit) cache.delete(cache.keys().next().value);
        cache.set(key, placements);
        return placements;
    };
}

async function main() {
    const { values } = parseArgs({ options: {
        teacher: { type: "string", default: "models/construction-weights.json" },
        policy: { type: "string" },
        alpha: { type: "string" },
        split: { type: "string", default: "train" },
        count: { type: "string", default: "6" },
        offset: { type: "string", default: "0" },
        candidates: { type: "string", default: "3" },
        stride: { type: "string", default: "3" },
        rollouts: { type: "string", default: "3" },
        horizon: { type: "string", default: "3" },
        exploration: { type: "string", default: "0.1" },
        output: { type: "string" },
    } });
    const teacher = readWeightModel(JSON.parse(readFileSync(values.teacher, "utf8")));
    if (teacher.agent !== "beam" || teacher.randomiser !== "14-bag") throw new Error("Expected a 14-bag GA beam teacher");
    const policy = values.policy ? readBotModel(JSON.parse(readFileSync(values.policy, "utf8"))) : teacher;
    if (values.policy && (!policy.residualScore || JSON.stringify(policy.teacher) !== JSON.stringify(teacher))) {
        throw new Error("Residual rollout policy must use the same GA teacher");
    }
    const alpha = values.alpha === undefined ? policy.alpha ?? 0 : Number(values.alpha);
    const construction = teacher.objectiveVersion === CONSTRUCTION_OBJECTIVE;
    const correctionLimit = construction ? DEFAULT_CORRECTION_LIMIT : undefined;
    if (values.policy && policy.correctionLimit !== correctionLimit) throw new Error("Rollout policy uses a different correction bound");
    validateAlpha(alpha, correctionLimit);
    const requestedExploration = Number(values.exploration);
    if (!(requestedExploration >= 0 && requestedExploration <= 1)) throw new Error("Exploration must be between zero and one");
    const exploration = values.split === "train" ? requestedExploration : 0;
    for (const key of ["count", "offset", "candidates", "stride", "rollouts", "horizon"]) {
        values[key] = Number(values[key]);
        if (!Number.isSafeInteger(values[key]) || values[key] < (key === "offset" ? 0 : 1)) throw new Error(`Invalid ${key}`);
    }
    if (!["train", "validation"].includes(values.split) || !values.output) throw new Error("Specify a train or validation split and output");
    const splitSeeds = getSeedSplits()[values.split];
    const seeds = splitSeeds.slice(values.offset, values.offset + values.count);
    if (seeds.length !== values.count) throw new Error("Seed range exceeds split");
    const stream = createWriteStream(values.output, { flags: "wx" });
    const completion = finished(stream);
    completion.catch(() => {});
    const write = async row => {
        if (!stream.write(JSON.stringify(row) + "\n")) await once(stream, "drain");
    };
    try {
        await once(stream, "open");
        await write({ encoding: NEURAL_ENCODING, inputSize: NEURAL_LAYER_SIZES[0], kind: "residual",
            teacher, labelVersion: construction ? 3 : 2, horizon: values.horizon,
            residualScale: correctionLimit ?? 50, ...(construction ? { correctionLimit } : {}),
            split: values.split, seeds, collection: {
                policy: values.policy ?? values.teacher, alpha, candidates: values.candidates,
                stride: values.stride, rollouts: values.rollouts, exploration,
                rolloutExploration: alpha > 0 ? exploration : 0,
            } });
        let samples = 0;
        let successfulRollouts = 0;
        for (const seed of seeds) {
            const env = createTrainingEnvironment({ seed, randomiser: teacher.randomiser });
            const enumeratePlacements = cachePlacements();
            const choose = createAgent("beam", 0, { ...policy, alpha, enumeratePlacements });
            const rolloutOptions = { exploration: alpha > 0 ? exploration : 0, enumeratePlacements };
            const rng = new RNG((seed ^ 0x568370ba) >>> 0);
            const labelRng = new RNG((seed ^ 0x9e3779b9) >>> 0);
            let state = env.observe();
            const seen = [state.current.name, ...state.next];
            while (!isTerminal(state, teacher)) {
                const move = choose(state);
                if (!move) break;
                const collect = state.stats.pieces % values.stride === 0;
                const explore = exploration > 0 && rng.nextFloat() < exploration;
                const alternatives = collect || explore ? [...enumeratePlacements(state)] : [];
                const played = explore ? rng.pick(alternatives) : move;
                if (collect) {
                    labelRng.shuffleArray(alternatives);
                    const candidates = [];
                    for (const candidate of [move, played, ...alternatives]) {
                        if (candidates.some(other => other.useHold === candidate.useHold && other.actions.join() === candidate.actions.join())) continue;
                        candidates.push(candidate);
                        if (candidates.length === values.candidates) break;
                    }
                    const scenarioSeeds = Array.from({ length: values.rollouts }, () => labelRng.next());
                    for (const candidate of candidates) {
                        const after = simulatePlacement(state, candidate);
                        const outcomes = scenarioSeeds.map(s => rollout(after, seen, s, choose, teacher, values.horizon, rolloutOptions));
                        successfulRollouts += outcomes.reduce((sum, result) => sum + result.success, 0);
                        const rolloutScores = outcomes.map(result => result.fitness);
                        const estimatedValue = rolloutScores.reduce((sum, value) => sum + value, 0) / rolloutScores.length;
                        const terms = explainBoard(after.board, teacher.weights, teacher.targetHeight, teacher.objectiveVersion);
                        const heuristicScore = terms.heuristic;
                        const estimatedStrategicValue = construction
                            ? outcomes.reduce((sum, value) => sum + value.strategicUtility, 0) / outcomes.length : undefined;
                        await write({ seed, pieceNumber: after.stats.pieces, input: Array.from(encodeNeuralState(after, teacher)),
                            heuristicScore, rolloutScores, estimatedValue,
                            ...(construction ? { strategicScore: terms.strategic, structuralScore: terms.structural,
                                estimatedStrategicValue, targetResidual: estimatedStrategicValue - terms.strategic }
                                : { targetResidual: estimatedValue - heuristicScore }) });
                        samples++;
                    }
                }
                const draws = Number(played.useHold && state.hold === null) + 1;
                state = env.step(played);
                if (!state.ended) seen.push(...state.next.slice(-draws));
            }
            console.log(`${values.split} seed ${seed}: ${samples} examples, ${successfulRollouts} successful rollouts so far`);
        }
        stream.end();
        await completion;
    } catch (error) {
        stream.destroy();
        throw error;
    }
}

main().catch(error => {
    console.error(error.message);
    process.exitCode = 1;
});
