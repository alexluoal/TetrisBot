import { BOARD_WIDTH, VISIBLE_HEIGHT } from "../mechanics/piece-rules.js";

const LEFT_PILLAR = [0, 1, 2];
const RIGHT_PILLAR = [7, 8, 9];
export const PILLAR_COLUMNS = Object.freeze([...LEFT_PILLAR, ...RIGHT_PILLAR]);
const CENTER_COLUMNS = [3, 4, 5, 6];
export const DEFAULT_TARGET_HEIGHT = 4;

export function validateTargetHeight(targetHeight) {
    if (!Number.isInteger(targetHeight) || targetHeight < 1 || targetHeight > VISIBLE_HEIGHT) {
        throw new RangeError(`targetHeight must be an integer from 1 to ${VISIBLE_HEIGHT}`);
    }
}

// The board is bottom-up, with null for empty cells and settled pieces stored separately from the active piece.
export function getColumnHeights(board) {
    const heights = Array(BOARD_WIDTH).fill(0);
    for (let x = 0; x < BOARD_WIDTH; x++) {
        for (let y = board.length - 1; y >= 0; y--) {
            if (board[y][x] !== null) {
                heights[x] = y + 1;
                break;
            }
        }
    }
    return heights;
}

function averageHeight(heights, columns) {
    return columns.reduce((sum, x) => sum + heights[x], 0) / columns.length;
}

function pillarHeights(heights) {
    return { left: averageHeight(heights, LEFT_PILLAR), right: averageHeight(heights, RIGHT_PILLAR) };
}

export function getPillarHeights(board) {
    return pillarHeights(getColumnHeights(board));
}

export function getPillarBalance(board) {
    const { left, right } = getPillarHeights(board);
    return Math.abs(left - right);
}

function pillarRoughness(heights) {
    let roughness = 0;
    for (const pillar of [LEFT_PILLAR, RIGHT_PILLAR]) {
        for (let i = 1; i < pillar.length; i++) {
            roughness += Math.abs(heights[pillar[i]] - heights[pillar[i - 1]]);
        }
    }
    return roughness;
}

export function getPillarRoughness(board) {
    return pillarRoughness(getColumnHeights(board));
}

function pillarHoles(board, heights) {
    let holes = 0;
    for (const x of PILLAR_COLUMNS) {
        for (let y = 0; y < heights[x]; y++) {
            if (board[y][x] === null) holes++;
        }
    }
    return holes;
}

export function countPillarHoles(board) {
    return pillarHoles(board, getColumnHeights(board));
}

export function countCenterCells(board) {
    let cells = 0;
    for (const row of board) {
        for (const x of CENTER_COLUMNS) {
            if (row[x] !== null) cells++;
        }
    }
    return cells;
}

export function extractFeatures(board, targetHeight = DEFAULT_TARGET_HEIGHT) {
    validateTargetHeight(targetHeight);
    return pillarFeatures(board, getColumnHeights(board), targetHeight, countCenterCells(board));
}

function pillarFeatures(board, heights, targetHeight, center) {
    const { left, right } = pillarHeights(heights);
    // Divide by the pillar width so a uniformly one-row-short pillar still costs one point.
    const heightError = PILLAR_COLUMNS.reduce((sum, x) => sum + Math.abs(heights[x] - targetHeight), 0);
    return {
        height: heightError / LEFT_PILLAR.length,
        balance: Math.abs(left - right),
        roughness: pillarRoughness(heights),
        holes: pillarHoles(board, heights),
        center,
    };
}

export function inspectConstruction(board, targetHeight = DEFAULT_TARGET_HEIGHT) {
    validateTargetHeight(targetHeight);
    const heights = getColumnHeights(board);
    let center = 0;
    let centerWeighted = 0;
    let overhang = 0;
    let centerHeight = 0;
    for (const x of CENTER_COLUMNS) {
        centerHeight = Math.max(centerHeight, heights[x]);
        for (let y = 0; y < heights[x]; y++) {
            if (board[y][x] === null) overhang++;
            else {
                center++;
                centerWeighted += (y + 1) ** 2;
            }
        }
    }
    let completedHeight = 0;
    let filledTargetCells = 0;
    for (let y = 0; y < targetHeight; y++) {
        let filled = 0;
        for (const x of PILLAR_COLUMNS) {
            if (board[y][x] !== null) filled++;
        }
        if (y === completedHeight && filled === PILLAR_COLUMNS.length) completedHeight++;
        filledTargetCells += filled;
    }
    // Track the uncapped completed height for diagnostics and the exact-setup metric.
    while (completedHeight >= targetHeight && completedHeight < board.length &&
           PILLAR_COLUMNS.every(x => board[completedHeight][x] !== null)) completedHeight++;
    const pillar = pillarFeatures(board, heights, targetHeight, center);
    return {
        ...pillar, completedHeight, filledTargetCells, centerWeighted, overhang, centerHeight,
        pillarMaxHeight: Math.max(...PILLAR_COLUMNS.map(x => heights[x])),
        balancePenalty: Math.max(0, pillar.balance - 2) ** 2,
    };
}
