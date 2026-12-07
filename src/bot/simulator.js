import { BOARD_WIDTH, fullRows, placementEndReason } from "../mechanics/piece-rules.js";
import { getSpawnPose, tracePlacement } from "./placement-search.js";

export function simulatePlacement(state, placement) {
    return simulatePlacementTrace(state, tracePlacement(state, placement));
}

export function simulatePlacementTrace(state, { pose, hold, next }) {
    if (!state.rules.placementMode) throw new Error("Call resetPlacementGame() before simulating placements");

    const board = state.board.map(row => [...row]);
    for (const [x, y] of pose.coords) board[y][x] = pose.name;

    const clearedRows = fullRows(board, cell => cell !== null);
    for (const y of clearedRows) board.splice(y, 1);
    for (const _ of clearedRows) board.push(Array(BOARD_WIDTH).fill(null));

    // Consume only the pieces visible in the snapshot. A live observation supplies newly revealed pieces.
    const nextPose = getSpawnPose(next[0], state.rules.kickTable);
    const endReason = placementEndReason(pose.coords, nextPose, (x, y) => board[y][x], state.rules.allowLockout);
    const ended = endReason !== null;
    return {
        ...state,
        rules: { ...state.rules },
        board,
        current: ended ? null : nextPose,
        next: ended ? [...next] : next.slice(1),
        hold,
        canHold: state.rules.allowHold,
        started: true,
        ended,
        endReason,
        phase: ended ? "ended" : nextPose ? "playing" : "spawning",
        clearedRows,
        stats: {
            pieces: state.stats.pieces + 1,
            lines: state.stats.lines + clearedRows.length,
        },
    };
}
