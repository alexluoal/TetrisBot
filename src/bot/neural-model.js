import { DEFAULT_TARGET_HEIGHT } from "./board-features.js";
import { CONSTRUCTION_OBJECTIVE, DEFAULT_MAX_PIECES } from "./objective.js";
import { STRUCTURAL_WEIGHTS } from "./evaluator.js";
import { NEURAL_ENCODING, NEURAL_LAYER_SIZES, encodeNeuralState } from "./neural-encoding.js";
import { readWeightModel } from "./weight-model.js";

export function readBotModel(report) {
    const residual = report?.kind === "residual";
    if (report?.kind !== "neural" && !residual) return readWeightModel(report);
    const sizes = NEURAL_LAYER_SIZES;
    if (report.version !== 1 || report.encoding !== NEURAL_ENCODING || !Array.isArray(report.sizes) ||
        report.sizes.length !== sizes.length || !sizes.every((size, i) => size === report.sizes[i]) ||
        !Array.isArray(report.layers) || report.layers.length !== sizes.length - 1) {
        throw new Error("Incompatible neural model architecture or encoding");
    }

    const layers = report.layers.map(({ weights, bias }, i) => {
        if (!Array.isArray(weights) || weights.length !== sizes[i] * sizes[i + 1] ||
            !Array.isArray(bias) || bias.length !== sizes[i + 1] ||
            !weights.every(Number.isFinite) || !bias.every(Number.isFinite)) {
            throw new Error(`Invalid neural model parameters for layer ${i + 1}`);
        }
        return { weights: Float32Array.from(weights), bias: Float32Array.from(bias) };
    });
    const teacher = readWeightModel({ version: 1, config: report.teacher, weights: report.teacher?.weights });

    function predict(input) {
        let activations = input;
        for (const [i, { weights, bias }] of layers.entries()) {
            const hidden = i < layers.length - 1;
            // Boards, piece encodings, and ReLU activations are sparse. Sum in input order.
            const activeInputs = [];
            if (hidden) {
                for (let k = 0; k < activations.length; k++) {
                    if (activations[k] !== 0) activeInputs.push(k);
                }
            }
            const output = new Float32Array(bias.length);
            for (let j = 0; j < output.length; j++) {
                const start = j * activations.length;
                let sum = bias[j];
                if (hidden) {
                    for (let index = 0; index < activeInputs.length; index++) {
                        const k = activeInputs[index];
                        sum += weights[start + k] * activations[k];
                    }
                } else {
                    for (let k = 0; k < activations.length; k++) sum += weights[start + k] * activations[k];
                }
                output[j] = hidden ? Math.max(0, sum) : sum;
            }
            activations = output;
        }
        return activations[0];
    }

    if (report.reference) {
        const { input, score } = report.reference;
        if (!Array.isArray(input) || input.length !== sizes[0] || !input.every(Number.isFinite) ||
            !Number.isFinite(score) || !(Math.abs(predict(input) - score) < 1e-4)) {
            throw new Error("Neural model reference prediction does not match");
        }
    }

    const score = (state, { targetHeight = DEFAULT_TARGET_HEIGHT, maxPieces = DEFAULT_MAX_PIECES } = {}) =>
        predict(encodeNeuralState(state, { targetHeight, maxPieces }));
    if (!residual) return { ...teacher, agent: "greedy", teacher, neuralScore: score };

    const { residualScale, correctionLimit, alpha = 1, agent = teacher.agent } = report;
    if (!Number.isFinite(residualScale) || residualScale <= 0) throw new Error("Invalid residual scale");
    if (!["beam", "greedy"].includes(agent)) throw new Error("Invalid residual agent");
    if (teacher.objectiveVersion === CONSTRUCTION_OBJECTIVE &&
        !(Number.isFinite(correctionLimit) && correctionLimit > 0 &&
            2 * correctionLimit < Math.min(...Object.values(STRUCTURAL_WEIGHTS)))) {
        throw new Error("Construction residual models require a correction bound below half a structural penalty");
    }
    validateAlpha(alpha, correctionLimit);
    return { ...teacher, agent, teacher, alpha, ...(correctionLimit === undefined ? {} : { correctionLimit }),
        residualScore: (state, objective) => residualScale * score(state, objective) };
}

export function validateAlpha(alpha, correctionLimit) {
    if (!Number.isFinite(alpha) || alpha < 0) throw new RangeError("alpha must be finite and nonnegative");
    if (correctionLimit !== undefined && (!Number.isFinite(correctionLimit) || correctionLimit <= 0 || alpha > 1)) {
        throw new RangeError("A bounded correction requires a positive finite limit and alpha between 0 and 1");
    }
}
