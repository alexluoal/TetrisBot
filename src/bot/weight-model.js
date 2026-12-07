import { validateTargetHeight } from "./board-features.js";
import { getDefaultWeights, STRUCTURAL_WEIGHTS } from "./evaluator.js";
import { CONSTRUCTION_OBJECTIVE, validateObjectiveVersion } from "./objective.js";
import { validateRandomiser } from "../mechanics/piece-bag.js";

export function readWeightModel(report) {
    if (report?.version !== 1 || !report.config || !report.weights) {
        throw new Error("Expected a version 1 heuristic training report");
    }

    const { objectiveVersion } = report.config;
    validateObjectiveVersion(objectiveVersion);
    const weights = {};
    for (const feature of Object.keys(getDefaultWeights(objectiveVersion))) {
        const weight = report.weights[feature];
        if (!Number.isFinite(weight) || weight < 0) {
            throw new RangeError(`Invalid model weight for ${feature}`);
        }
        if (objectiveVersion === CONSTRUCTION_OBJECTIVE && Object.hasOwn(STRUCTURAL_WEIGHTS, feature) &&
            weight !== STRUCTURAL_WEIGHTS[feature]) throw new RangeError(`Invalid fixed structural weight for ${feature}`);
        weights[feature] = weight;
    }

    const { agent, targetHeight, maxPieces, depth, beamWidth, randomiser } = report.config;
    if (agent !== "greedy" && agent !== "beam") throw new RangeError("Invalid model agent");
    validateTargetHeight(targetHeight);
    for (const [name, value] of Object.entries({ maxPieces, depth, beamWidth })) {
        if (!Number.isSafeInteger(value) || value < 1) throw new RangeError(`Invalid model ${name}`);
    }
    if (randomiser !== undefined) validateRandomiser(randomiser);
    return { agent, targetHeight, maxPieces, depth, beamWidth, randomiser, weights,
        ...(objectiveVersion === undefined ? {} : { objectiveVersion }) };
}
