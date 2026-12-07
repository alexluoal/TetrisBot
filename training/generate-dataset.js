import { createWriteStream, readFileSync } from "node:fs";
import { once } from "node:events";
import { finished } from "node:stream/promises";
import { parseArgs } from "node:util";
import { readWeightModel } from "../src/bot/weight-model.js";
import { NEURAL_ENCODING, NEURAL_LAYER_SIZES, encodeNeuralState } from "../src/bot/neural-encoding.js";
import { searchBeam } from "../src/bot/beam-search.js";
import { evaluateState } from "../src/bot/evaluator.js";
import { isTerminal } from "../src/bot/objective.js";
import { simulatePlacement } from "../src/bot/simulator.js";
import { RNG } from "../src/mechanics/piece-bag.js";
import { createTrainingEnvironment } from "./environment.js";
import { getSeedSplits } from "./seeds.js";

function positiveInteger(name, value) {
    const number = Number(value);
    if (!Number.isSafeInteger(number) || number < 1) throw new Error(`${name} must be a positive integer`);
    return number;
}

function teacherValue(state, teacher, labelDepth) {
    const { evaluation } = searchBeam(state, { ...teacher, depth: labelDepth }) ??
        { evaluation: evaluateState(state, teacher) };
    if (evaluation.status === "success") return 1;
    if (evaluation.status === "game_over") return -1;
    // Compress the long negative tail and preserve board quality at the piece limit.
    return evaluation.score / (50 + Math.abs(evaluation.score));
}

async function main() {
    const { values } = parseArgs({ options: {
        teacher: { type: "string", default: "models/beam-weights.json" },
        split: { type: "string", default: "train" },
        count: { type: "string", default: "25" },
        offset: { type: "string", default: "0" },
        candidates: { type: "string" },
        "label-depth": { type: "string", default: "1" },
        output: { type: "string" },
    } });
    const teacher = readWeightModel(JSON.parse(readFileSync(values.teacher, "utf8")));
    if (teacher.agent !== "beam") throw new Error("Use a beam-trained heuristic as the teacher");
    if (values.split !== "train" && values.split !== "validation") throw new Error("Use the train or validation split");
    if (!values.output) throw new Error("Specify --output for the JSONL dataset");
    const count = positiveInteger("count", values.count);
    const offset = Number(values.offset);
    const seeds = getSeedSplits()[values.split];
    if (!Number.isSafeInteger(offset) || offset < 0 || offset + count > seeds.length) throw new Error("Invalid seed range");
    const sampleSize = values.candidates === undefined ? Infinity : positiveInteger("candidates", values.candidates);
    const labelDepth = positiveInteger("label-depth", values["label-depth"]);

    const stream = createWriteStream(values.output, { flags: "wx" });
    const completion = finished(stream);
    completion.catch(() => {});
    const write = async row => {
        if (!stream.write(JSON.stringify(row) + "\n")) await once(stream, "drain");
    };
    try {
        await once(stream, "open");
        await write({ encoding: NEURAL_ENCODING, inputSize: NEURAL_LAYER_SIZES[0], teacher, labelDepth,
            labelVersion: 1, split: values.split, seeds: seeds.slice(offset, offset + count) });
        let samples = 0;
        for (const [i, seed] of seeds.slice(offset, offset + count).entries()) {
            const environment = createTrainingEnvironment({ seed, randomiser: teacher.randomiser });
            const rng = new RNG(seed);
            let state = environment.observe();
            while (!isTerminal(state, teacher)) {
                const plan = searchBeam(state, teacher);
                if (!plan) break;

                const moves = environment.getReachablePlacements();
                if (moves.length > sampleSize) {
                    const choice = moves.findIndex(move => move.useHold === plan.firstPlacement.useHold &&
                        move.actions.join(",") === plan.firstPlacement.actions.join(","));
                    if (choice < 0) throw new Error("Teacher selected a placement outside the reachable set");
                    const [selected] = moves.splice(choice, 1);
                    rng.shuffleArray(moves);
                    moves.length = sampleSize - 1;
                    moves.push(selected);
                }
                for (const move of moves) {
                    const after = simulatePlacement(state, move);
                    await write({ seed, pieceNumber: after.stats.pieces, input: Array.from(encodeNeuralState(after, teacher)),
                        target: teacherValue(after, teacher, labelDepth) });
                    samples++;
                }
                state = environment.step(plan.firstPlacement);
            }
            if ((i + 1) % 5 === 0 || i + 1 === count) console.log(`${values.split} ${i + 1}/${count} seeds, ${samples} examples`);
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
