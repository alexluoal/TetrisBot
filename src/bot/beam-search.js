import { compareEvaluations, evaluateState } from "./evaluator.js";
import { isTerminal } from "./objective.js";
import { getReachablePlacements } from "./placement-search.js";
import { simulatePlacement } from "./simulator.js";

export const DEFAULT_SEARCH_DEPTH = 2;
export const DEFAULT_BEAM_WIDTH = 10;

function stateKey({ board, current, next, hold, canHold }) {
    // Piece colors do not affect future moves, but garbage can change the top-out reason.
    const occupancy = board.map(row => row.map(cell => cell === null ? "." : cell === "G" ? "G" : "#").join("")).join("");
    return JSON.stringify([occupancy, current?.name, current?.location, current?.rotation, next, hold, canHold]);
}

export function searchBeam(state, {
    depth = DEFAULT_SEARCH_DEPTH,
    beamWidth = DEFAULT_BEAM_WIDTH,
    enumeratePlacements = getReachablePlacements,
    ...evaluationOptions
} = {}) {
    if (!Number.isSafeInteger(depth) || depth < 1) throw new RangeError("depth must be a positive safe integer");
    if (!Number.isSafeInteger(beamWidth) || beamWidth < 1) throw new RangeError("beamWidth must be a positive safe integer");
    if (isTerminal(state, evaluationOptions) || !state.current) return null;

    // Budget for the next spawn check and for one extra draw if the hold slot starts empty.
    const holdDraw = state.rules.allowHold && state.hold === null ? 1 : 0;
    const horizon = Math.min(depth, Math.max(1, state.next.length - holdDraw));
    let frontier = [{ state, firstPlacement: null }];
    let best = null;

    for (let ply = 0; ply < horizon; ply++) {
        const candidates = [];
        for (const node of frontier) {
            for (const placement of enumeratePlacements(node.state)) {
                const after = simulatePlacement(node.state, placement);
                const evaluation = evaluateState(after, evaluationOptions);
                const firstPlacement = node.firstPlacement ?? placement;
                if (evaluation.status === "success") return { firstPlacement, evaluation };
                candidates.push({ state: after, evaluation, firstPlacement });
            }
        }
        if (candidates.length === 0) break;

        candidates.sort((a, b) => compareEvaluations(a.evaluation, b.evaluation));
        best = candidates[0];
        if (ply + 1 === horizon) break;

        frontier = [];
        const seen = new Set();
        for (const candidate of candidates) {
            if (candidate.evaluation.status !== "in_progress" || !candidate.state.current) continue;
            const key = stateKey(candidate.state);
            if (seen.has(key)) continue;
            seen.add(key);
            frontier.push(candidate);
            if (frontier.length === beamWidth) break;
        }
        if (frontier.length === 0) break;
    }
    return best;
}

export function chooseBeamPlacement(state, options) {
    return searchBeam(state, options)?.firstPlacement ?? null;
}
