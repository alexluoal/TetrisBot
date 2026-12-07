import { compareEvaluations, evaluateState } from "./evaluator.js";
import { isTerminal } from "./objective.js";
import { getReachablePlacements } from "./placement-search.js";
import { simulatePlacement } from "./simulator.js";

export function chooseGreedyPlacement(state, options = {}) {
    if (isTerminal(state, options)) return null;

    let bestPlacement = null;
    let best = null;
    for (const placement of getReachablePlacements(state)) {
        const after = simulatePlacement(state, placement);
        const candidate = evaluateState(after, options);
        if (!best || compareEvaluations(candidate, best) < 0) {
            best = candidate;
            bestPlacement = placement;
        }
    }
    return bestPlacement;
}
