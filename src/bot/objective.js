import {
    countCenterCells,
    countPillarHoles,
    DEFAULT_TARGET_HEIGHT,
    getColumnHeights,
    inspectConstruction,
    PILLAR_COLUMNS,
    validateTargetHeight,
} from "./board-features.js";

export const DEFAULT_MAX_PIECES = 30;
export const CONSTRUCTION_OBJECTIVE = 2;

export function validateObjectiveVersion(version = 1) {
    if (version !== 1 && version !== CONSTRUCTION_OBJECTIVE) throw new RangeError("Invalid objective version");
}

export function isValidSetup({ board }, targetHeight = DEFAULT_TARGET_HEIGHT) {
    validateTargetHeight(targetHeight);
    const heights = getColumnHeights(board);
    return PILLAR_COLUMNS.every(x => heights[x] === targetHeight) &&
        countPillarHoles(board) === 0 && countCenterCells(board) === 0;
}

export function isConstructionSuccess(features, targetHeight) {
    return features.completedHeight >= targetHeight && features.holes === 0 && features.balance <= 2 &&
        features.center <= 4 && features.centerHeight <= 2 && features.overhang === 0;
}

export function isComboReady(features, targetHeight) {
    // An exact, empty well is the currently verified combo-ready shape.
    return features.completedHeight === targetHeight && features.pillarMaxHeight === targetHeight && features.center === 0;
}

export function getEpisodeStatus(state, { targetHeight = DEFAULT_TARGET_HEIGHT, maxPieces = DEFAULT_MAX_PIECES,
    objectiveVersion = 1 } = {}, construction) {
    validateTargetHeight(targetHeight);
    validateObjectiveVersion(objectiveVersion);
    if (!Number.isSafeInteger(maxPieces) || maxPieces < 1) {
        throw new RangeError("maxPieces must be a positive safe integer");
    }

    if (state.ended) return "game_over";
    const success = objectiveVersion === CONSTRUCTION_OBJECTIVE
        ? isConstructionSuccess(construction ?? inspectConstruction(state.board, targetHeight), targetHeight)
        : isValidSetup(state, targetHeight);
    if (success) return "success";
    if (state.stats.pieces >= maxPieces) return "piece_limit";
    return "in_progress";
}

export function isTerminal(state, options) {
    return getEpisodeStatus(state, options) !== "in_progress";
}

// Averaging this score across completed episodes gives the setup success rate.
export function getEpisodeScore(state, options) {
    return getEpisodeStatus(state, options) === "success" ? 1 : 0;
}
