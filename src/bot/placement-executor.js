import { cellsKey, tracePlacement } from "./placement-search.js";
import { simulatePlacementTrace } from "./simulator.js";

function samePose(expected, actual) {
    if (!expected || !actual) return expected === actual;
    return expected.name === actual.name && expected.rotation === actual.rotation &&
        expected.location.every((value, index) => value === actual.location[index]) &&
        cellsKey(expected.coords) === cellsKey(actual.coords);
}

export async function executePlacement(bot, placement) {
    const initial = bot.observe();
    if (!initial.rules.placementMode) throw new Error("Call resetPlacementGame() before executing placements");

    const trace = tracePlacement(initial, placement);
    const predicted = simulatePlacementTrace(initial, trace);
    const initialBoard = JSON.stringify(initial.board);
    let actual = initial;
    for (const { action, pose } of trace.steps) {
        actual = await bot.act(action);
        if (action === "hardDrop") break;
        if (actual.ended || actual.stats.pieces !== initial.stats.pieces ||
            !samePose(pose, actual.current) || JSON.stringify(actual.board) !== initialBoard) {
            throw new Error(`Placement diverged after ${action}. Observe again before replanning.`);
        }
    }

    if (actual.ended !== predicted.ended || actual.endReason !== predicted.endReason ||
        !samePose(predicted.current, actual.current) ||
        actual.hold !== predicted.hold || actual.canHold !== predicted.canHold ||
        !predicted.next.every((piece, index) => piece === actual.next[index]) ||
        actual.stats.pieces !== predicted.stats.pieces || actual.stats.lines !== predicted.stats.lines ||
        JSON.stringify(actual.board) !== JSON.stringify(predicted.board)) {
        throw new Error("Live game differs from the simulated result after hard drop");
    }
    return actual;
}
