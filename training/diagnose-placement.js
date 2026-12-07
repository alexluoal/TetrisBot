import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { getColumnHeights, inspectConstruction } from "../src/bot/board-features.js";
import { searchBeam } from "../src/bot/beam-search.js";
import { evaluateState, explainBoard } from "../src/bot/evaluator.js";
import { readBotModel } from "../src/bot/neural-model.js";
import { isTerminal } from "../src/bot/objective.js";
import { simulatePlacement } from "../src/bot/simulator.js";
import { createTrainingEnvironment } from "./environment.js";

function describe(state, after, move, options) {
    const terms = explainBoard(after.board, options.weights, options.targetHeight, options.objectiveVersion);
    const { status, score } = evaluateState(after, options);
    const continuation = options.depth > 1 && !isTerminal(after, options)
        ? searchBeam(after, { ...options, depth: options.depth - 1 })?.evaluation : null;
    return {
        move, status, ...terms, combined: score,
        neuralCorrection: options.residualScore && options.alpha > 0 && ["in_progress", "piece_limit"].includes(status)
            ? options.residualScore(after, options) : 0,
        weightedCorrection: score - terms.heuristic, continuation: continuation ?? null,
        changes: changes(state, after, options.targetHeight),
        pillarHeights: getColumnHeights(after.board).filter((_, x) => x < 3 || x > 6),
    };
}

function changes(before, after, targetHeight) {
    const a = inspectConstruction(before.board, targetHeight);
    const b = inspectConstruction(after.board, targetHeight);
    return { holes: b.holes - a.holes, overhang: b.overhang - a.overhang,
        imbalance: b.balancePenalty - a.balancePenalty };
}

function diagnose(seed, options, problem) {
    const env = createTrainingEnvironment({ seed, randomiser: options.randomiser });
    let state = env.observe();
    while (!isTerminal(state, options)) {
        const choice = searchBeam(state, options);
        if (!choice) break;
        const actual = simulatePlacement(state, choice.firstPlacement);
        if (changes(state, actual, options.targetHeight)[problem] > 0) {
            const alternatives = env.getReachablePlacements()
                .filter(move => move.cells.every(([x]) => x >= 3 && x <= 6))
                .map(move => ({ move, after: simulatePlacement(state, move) }))
                .filter(({ after }) => !after.ended && Object.values(changes(state, after, options.targetHeight)).every(value => value <= 0))
                .map(({ move, after }) => describe(state, after, move, options))
                .sort((a, b) => b.combined - a.combined);
            if (alternatives.length) return {
                placement: state.stats.pieces + 1, selected: describe(state, actual, choice.firstPlacement, options),
                actualBeamFrontier: choice.evaluation, centerAlternative: alternatives[0],
            };
        }
        state = env.step(choice.firstPlacement);
    }
    return { placements: state.stats.pieces };
}

const { values } = parseArgs({ options: {
    seed: { type: "string", default: "467" },
    model: { type: "string", default: "models/residual-model.json" },
    problem: { type: "string", default: "holes" },
} });
const seed = Number(values.seed);
if (!Number.isSafeInteger(seed)) throw new RangeError("Expected an integer seed");
if (!["holes", "overhang", "imbalance"].includes(values.problem)) throw new Error("Choose holes, overhang, or imbalance");
const model = readBotModel(JSON.parse(readFileSync(values.model, "utf8")));
if (!model.residualScore) throw new Error("Expected a residual model");
const agents = [
    ["manual", { ...model.teacher, weights: undefined }],
    ["GA", { ...model.teacher }],
    ...[0.25, 1].map(alpha => [`residual alpha ${alpha}`, { ...model, alpha }]),
];
for (const [agent, options] of agents) {
    console.log(JSON.stringify({ agent, seed, problem: values.problem, ...diagnose(seed, options, values.problem) }));
}
