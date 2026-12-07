import assert from "node:assert/strict";
import { test } from "node:test";
import {
    countCenterCells,
    countPillarHoles,
    extractFeatures,
    getColumnHeights,
    getPillarBalance,
    getPillarHeights,
    getPillarRoughness,
} from "../src/bot/board-features.js";
import { DEFAULT_WEIGHTS, evaluateBoard } from "../src/bot/evaluator.js";
import { getEpisodeScore, getEpisodeStatus, isTerminal, isValidSetup } from "../src/bot/objective.js";
import { BOARD_HEIGHT, BOARD_WIDTH } from "../src/mechanics/piece-rules.js";

function makeBoard(heights = Array(BOARD_WIDTH).fill(0)) {
    return Array.from({ length: BOARD_HEIGHT }, (_, y) => heights.map(height => y < height ? "t" : null));
}

function makeState(board, pieces = 0, ended = false) {
    return { board, stats: { pieces }, ended };
}

test("extracts all five penalties with bottom-up coordinates and pillar-only holes and roughness", () => {
    const heights = [4, 2, 3, 0, 0, 0, 0, 2, 2, 2];
    const board = makeBoard(heights);
    board[1][0] = null;
    board[0][7] = null;
    board[10][3] = "G";
    board[0][6] = "o";

    assert.deepEqual(getColumnHeights(board), [4, 2, 3, 11, 0, 0, 1, 2, 2, 2]);
    assert.deepEqual(getPillarHeights(board), { left: 3, right: 2 });
    assert.equal(getPillarBalance(board), 1);
    assert.equal(getPillarRoughness(board), 3);
    assert.equal(countPillarHoles(board), 2);
    assert.equal(countCenterCells(board), 2);
    assert.deepEqual(extractFeatures(board), { height: 3, balance: 1, roughness: 3, holes: 2, center: 2 });
    assert.equal(evaluateBoard(board), -51);
    assert.equal(evaluateBoard(board, { holes: 0, center: 0 }), -15);
});

test("evaluates an empty board and accepts a different target height", () => {
    const empty = makeBoard();
    assert.deepEqual(extractFeatures(empty), { height: 8, balance: 0, roughness: 0, holes: 0, center: 0 });
    assert.equal(evaluateBoard(empty), -16);
    assert.equal(evaluateBoard(empty, DEFAULT_WEIGHTS, 8), -32);
    assert.deepEqual(empty, makeBoard());
    assert.throws(() => evaluateBoard(empty, { holes: -1 }), /nonnegative/);
    assert.throws(() => evaluateBoard(empty, { center: Infinity }), /finite/);
    assert.throws(() => extractFeatures(empty, 4.5), /targetHeight/);
});

test("height penalty counts short and tall columns separately on either pillar", () => {
    const unevenLeft = makeBoard([3, 4, 5, 0, 0, 0, 0, 4, 4, 4]);
    const unevenRight = makeBoard([4, 4, 4, 0, 0, 0, 0, 5, 4, 3]);
    const uniformlyShort = makeBoard([3, 3, 3, 0, 0, 0, 0, 4, 4, 4]);

    assert.equal(extractFeatures(unevenLeft).height, 2 / 3);
    assert.equal(extractFeatures(unevenRight).height, 2 / 3);
    assert.equal(extractFeatures(uniformlyShort).height, 1);
});

test("strict success requires each column to be the exact height, with solid pillars and an empty center", () => {
    const perfect = makeBoard([4, 4, 4, 0, 0, 0, 0, 4, 4, 4]);
    const uneven = makeBoard([3, 4, 5, 0, 0, 0, 0, 4, 4, 4]);
    assert.equal(isValidSetup(makeState(perfect)), true);
    assert.equal(evaluateBoard(perfect), 0);
    assert.equal(isValidSetup(makeState(perfect), 8), false);
    assert.equal(isValidSetup(makeState(uneven)), false);
    assert.equal(evaluateBoard(uneven, { roughness: 0 }), -4 / 3);

    const hole = structuredClone(perfect);
    hole[0][1] = null;
    assert.equal(isValidSetup(makeState(hole)), false);

    const hiddenBlock = structuredClone(perfect);
    hiddenBlock[25][3] = "z";
    assert.equal(isValidSetup(makeState(hiddenBlock)), false);
});

test("episode outcome distinguishes success, game over, and reaching the piece limit", () => {
    const options = { targetHeight: 8, maxPieces: 12 };
    const empty = makeBoard();
    const perfect = makeBoard([8, 8, 8, 0, 0, 0, 0, 8, 8, 8]);
    for (const [state, status] of [
        [makeState(empty, 11), "in_progress"],
        [makeState(empty, 12), "piece_limit"],
        [makeState(empty, 8, true), "game_over"],
        [makeState(perfect, 12), "success"],
        [makeState(perfect, 12, true), "game_over"],
    ]) {
        assert.equal(getEpisodeStatus(state, options), status);
        assert.equal(isTerminal(state, options), status !== "in_progress");
        assert.equal(getEpisodeScore(state, options), status === "success" ? 1 : 0);
    }
    assert.throws(() => isTerminal(makeState(empty), { maxPieces: 0 }), /maxPieces/);
});
