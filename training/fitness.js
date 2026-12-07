import { inspectConstruction, PILLAR_COLUMNS } from "../src/bot/board-features.js";
import { CONSTRUCTION_WEIGHTS, STRUCTURAL_WEIGHTS } from "../src/bot/evaluator.js";
import { CONSTRUCTION_OBJECTIVE } from "../src/bot/objective.js";

export function measureTrainingEpisode({ metrics, state, construction }) {
    return measureBoardUtility(state.board, metrics.target_height, {
        success: metrics.success, topOut: metrics.top_out, holes: metrics.pillar_holes, center: metrics.center_cells,
        objectiveVersion: metrics.objective_version, construction,
    });
}

function terminalUtility(quality, success, topOut) {
    const bounded = Math.max(-99, Math.min(99, quality));
    if (topOut) return -100 + Math.min(0, bounded);
    if (success) return 100 + Math.max(0, bounded);
    return bounded;
}

export function measureBoardUtility(board, targetHeight, { success, topOut, holes, center, objectiveVersion, construction }) {
    if (objectiveVersion === CONSTRUCTION_OBJECTIVE) {
        const features = construction ?? inspectConstruction(board, targetHeight);
        const weights = CONSTRUCTION_WEIGHTS;
        const strategic = weights.completed * Math.min(features.completedHeight, targetHeight) +
            weights.progress * features.filledTargetCells - weights.center * features.centerWeighted -
            weights.balance * features.balancePenalty - weights.roughness * features.roughness - weights.height * features.height;
        const structural = -STRUCTURAL_WEIGHTS.holes * features.holes - STRUCTURAL_WEIGHTS.overhang * features.overhang;
        return {
            fitness: terminalUtility(strategic + structural, success, topOut),
            strategicUtility: terminalUtility(strategic, success, topOut),
            progress: features.filledTargetCells / (targetHeight * PILLAR_COLUMNS.length),
            success, topOut,
        };
    }
    let filledTargetCells = 0;
    for (let y = 0; y < targetHeight; y++) {
        for (const x of PILLAR_COLUMNS) {
            if (board[y][x] !== null) filledTargetCells++;
        }
    }
    const progress = filledTargetCells / (targetHeight * PILLAR_COLUMNS.length);
    const fitness = 100 * success + 20 * progress - 5 * holes - 3 * center - 20 * topOut;
    return { fitness, progress, success, topOut };
}
