import { DEFAULT_TARGET_HEIGHT, extractFeatures, inspectConstruction } from "./board-features.js";
import { CONSTRUCTION_OBJECTIVE, getEpisodeStatus } from "./objective.js";

export const DEFAULT_WEIGHTS = Object.freeze({
    height: 2,
    balance: 3,
    roughness: 2,
    holes: 10,
    center: 8,
});

export const STRUCTURAL_WEIGHTS = Object.freeze({ holes: 30, overhang: 20 });
export const CONSTRUCTION_WEIGHTS = Object.freeze({
    completed: 10, progress: 1, height: 2, balance: 5, roughness: 2,
    ...STRUCTURAL_WEIGHTS, center: 0.5,
});
export const DEFAULT_CORRECTION_LIMIT = 9;

export function getDefaultWeights(version) {
    return version === CONSTRUCTION_OBJECTIVE ? CONSTRUCTION_WEIGHTS : DEFAULT_WEIGHTS;
}

function constructionFeatures(board, targetHeight, construction = inspectConstruction(board, targetHeight)) {
    const { completedHeight, filledTargetCells, height, balancePenalty, roughness, holes, overhang, centerWeighted } = construction;
    return { completed: Math.min(completedHeight, targetHeight), progress: filledTargetCells, height,
        balance: balancePenalty, roughness, holes, overhang, center: centerWeighted };
}

function scoreFeatures(features, weights, version, contributions) {
    const defaults = getDefaultWeights(version);
    let strategic = 0;
    let structural = 0;
    for (const [feature, value] of Object.entries(features)) {
        const fixed = version === CONSTRUCTION_OBJECTIVE && Object.hasOwn(STRUCTURAL_WEIGHTS, feature);
        const weight = fixed ? STRUCTURAL_WEIGHTS[feature]
            : weights && Object.hasOwn(weights, feature) ? weights[feature] : defaults[feature];
        if (!Number.isFinite(weight) || weight < 0) {
            throw new RangeError(`Weight for ${feature} must be finite and nonnegative`);
        }
        const contribution = (feature === "completed" || feature === "progress" ? weight : -weight) * value;
        if (contributions) contributions[feature] = contribution;
        if (fixed) structural += contribution;
        else strategic += contribution;
    }
    return { strategic, structural, heuristic: strategic + structural };
}

export function explainBoard(board, weights, targetHeight = DEFAULT_TARGET_HEIGHT, version = 1) {
    const features = version === CONSTRUCTION_OBJECTIVE
        ? constructionFeatures(board, targetHeight) : extractFeatures(board, targetHeight);
    const contributions = {};
    return { features, contributions, ...scoreFeatures(features, weights, version, contributions) };
}

export function evaluateBoard(board, weights, targetHeight, version) {
    return explainBoard(board, weights, targetHeight, version).heuristic;
}

const episodePriority = { game_over: 0, piece_limit: 1, in_progress: 2, success: 3 };

export function evaluateState(state, { weights, neuralScore, residualScore, alpha = 1, correctionLimit,
    heuristicVersion, ...objective } = {}) {
    const targetHeight = objective.targetHeight ?? DEFAULT_TARGET_HEIGHT;
    const version = heuristicVersion ?? objective.objectiveVersion ?? 1;
    const construction = objective.objectiveVersion === CONSTRUCTION_OBJECTIVE || version === CONSTRUCTION_OBJECTIVE
        ? inspectConstruction(state.board, targetHeight) : undefined;
    const status = getEpisodeStatus(state, objective, construction);
    const features = version === CONSTRUCTION_OBJECTIVE
        ? constructionFeatures(state.board, targetHeight, construction) : extractFeatures(state.board, targetHeight);
    const { heuristic } = scoreFeatures(features, weights, version);
    let score = heuristic;
    if (status === "in_progress" || status === "piece_limit") {
        if (residualScore && alpha !== 0) {
            const residual = residualScore(state, objective);
            const correction = correctionLimit === undefined ? residual : correctionLimit * Math.tanh(residual / correctionLimit);
            score += alpha * correction;
        } else if (neuralScore && !residualScore) {
            score = neuralScore(state, objective);
        }
    }
    return { status, priority: episodePriority[status], score };
}

export function compareEvaluations(a, b) {
    return b.priority - a.priority || (a.score === b.score ? 0 : b.score - a.score);
}
