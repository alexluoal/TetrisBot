import { BOARD_HEIGHT, BOARD_WIDTH, PLACEMENT_PREVIEW_COUNT, VISIBLE_HEIGHT } from "../mechanics/piece-rules.js";

const PIECES = "iotszjl";
const BOARD_CELLS = BOARD_WIDTH * BOARD_HEIGHT;
const CATEGORIES = PIECES.length * (2 + PLACEMENT_PREVIEW_COUNT);
export const NEURAL_ENCODING = "teti-placement-v1";
export const NEURAL_LAYER_SIZES = Object.freeze([BOARD_CELLS + CATEGORIES + 4, 128, 64, 1]);

export function encodeNeuralState(state, { targetHeight, maxPieces }) {
    const input = new Float32Array(NEURAL_LAYER_SIZES[0]);
    for (let y = 0; y < BOARD_HEIGHT; y++) {
        for (let x = 0; x < BOARD_WIDTH; x++) {
            input[y * BOARD_WIDTH + x] = Number(state.board[y][x] !== null);
        }
    }

    const pieces = [state.current?.name];
    for (let i = 0; i < PLACEMENT_PREVIEW_COUNT; i++) pieces.push(state.next[i]);
    pieces.push(state.hold);
    for (let slot = 0; slot < pieces.length; slot++) {
        if (!pieces[slot]) continue;
        const index = PIECES.indexOf(pieces[slot]);
        if (index >= 0) input[BOARD_CELLS + slot * PIECES.length + index] = 1;
    }

    input[BOARD_CELLS + CATEGORIES] = Number(state.hold === null);
    input[BOARD_CELLS + CATEGORIES + 1] = Number(state.canHold);
    input[BOARD_CELLS + CATEGORIES + 2] = targetHeight / VISIBLE_HEIGHT;
    input[BOARD_CELLS + CATEGORIES + 3] = Math.max(0, maxPieces - state.stats.pieces) / maxPieces;
    return input;
}
