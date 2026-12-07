import { KICKS } from "../data/kicks.js";

export const BOARD_WIDTH = 10;
export const BOARD_HEIGHT = 40;
export const VISIBLE_HEIGHT = 20;
export const PLACEMENT_PREVIEW_COUNT = 5;

export function shapeCells(shape, [x, y] = [0, 0]) {
    const cells = [];
    shape.toReversed().forEach((row, localY) => {
        row.forEach((cell, localX) => {
            if (cell === 1) cells.push([x + localX, y + localY]);
        });
    });
    return cells;
}

export function pieceCells(piece, rotation, location) {
    return shapeCells(piece[`shape${rotation}`], location);
}

export function spawnPose(piece, kickTable) {
    const { name } = piece;
    const location = [name === "o" ? 4 : 3, name === "o" ? 21 : name === "i" ? 19 : 20];
    const rotation = KICKS[kickTable].spawn_rotation?.[name] ?? 0;
    return { name, location, rotation, coords: pieceCells(piece, rotation, location) };
}

export function shiftedCells(cells, dx, dy) {
    return cells.map(([x, y]) => [x + dx, y + dy]);
}

export function cellsFit(cells, occupied) {
    return cells.every(([x, y]) =>
        x >= 0 && x < BOARD_WIDTH && y >= 0 && y < BOARD_HEIGHT && !occupied(x, y)
    );
}

export function findRotation(piece, location, from, change, kickTable, occupied) {
    if (piece.name === "o") return null;

    const rotation = (from + change + 4) % 4;
    const section = piece.name === "i" ? "i_kicks" : "kicks";
    const kicks = KICKS[kickTable][section]?.[`${from}${rotation}`] ?? [];
    const coords = pieceCells(piece, rotation, location);

    // The table uses downward-positive Y. Teti's board counts upwards.
    for (const [dx, dy] of [[0, 0], ...kicks]) {
        const offset = [dx, 0 - dy];
        const kicked = shiftedCells(coords, ...offset);
        if (cellsFit(kicked, occupied)) {
            return { rotation, offset, coords: kicked };
        }
    }
    return null;
}

export function hardDropDistance(cells, occupied) {
    if (cells.length === 0) return 0;
    let distance = 0;
    while (cellsFit(shiftedCells(cells, 0, -distance - 1), occupied)) distance++;
    return distance;
}

export function fullRows(board, occupied) {
    const rows = [];
    for (let y = board.length - 1; y >= 0; y--) {
        if (board[y].length === BOARD_WIDTH && board[y].every(occupied)) rows.push(y);
    }
    return rows;
}

export function placementEndReason(lockedCells, nextPose, cellAt, allowLockout) {
    if (nextPose && !cellsFit(nextPose.coords, (x, y) => cellAt(x, y) !== null)) {
        return nextPose.coords.some(([x, y]) => cellAt(x, y) === "G") ? "Topout" : "Blockout";
    }
    if (allowLockout && lockedCells.every(([, y]) => y >= VISIBLE_HEIGHT)) return "Lockout";
    return null;
}
