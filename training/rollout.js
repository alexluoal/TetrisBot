import { RNG } from "../src/mechanics/piece-bag.js";
import { PLACEMENT_PREVIEW_COUNT } from "../src/mechanics/piece-rules.js";
import { extractFeatures, inspectConstruction } from "../src/bot/board-features.js";
import { CONSTRUCTION_OBJECTIVE, getEpisodeStatus } from "../src/bot/objective.js";
import { getReachablePlacements } from "../src/bot/placement-search.js";
import { simulatePlacement } from "../src/bot/simulator.js";
import { measureBoardUtility } from "./fitness.js";

const BAG = [..."iijjlloossttzz"];

export function sampleBagTail(seen, seed, count) {
    const rng = new RNG(seed);
    const remainder = [...BAG];
    for (const piece of seen.slice(seen.length - seen.length % BAG.length)) {
        const index = remainder.indexOf(piece);
        if (index < 0) throw new Error("Observed sequence violates 14-bag");
        remainder.splice(index, 1);
    }
    const tail = rng.shuffleArray(remainder);
    while (tail.length < count) tail.push(...rng.shuffleArray([...BAG]));
    return tail.slice(0, count);
}

export function rollout(initial, seen, seed, choose, objective, horizon, {
    exploration = 0, enumeratePlacements = getReachablePlacements,
} = {}) {
    const tail = sampleBagTail(seen, seed, horizon + PLACEMENT_PREVIEW_COUNT + 1);
    const rng = new RNG((seed ^ 0x27d4eb2d) >>> 0);
    let revealed = 0;
    let state = initial;
    let status = getEpisodeStatus(state, objective);
    for (let i = 0; i < horizon && status === "in_progress"; i++) {
        const needed = PLACEMENT_PREVIEW_COUNT - state.next.length;
        state = { ...state, next: [...state.next, ...tail.slice(revealed, revealed + needed)] };
        revealed += needed;
        const move = exploration > 0 && rng.nextFloat() < exploration
            ? rng.pick(enumeratePlacements(state)) : choose(state);
        if (!move) break;
        state = simulatePlacement(state, move);
        status = getEpisodeStatus(state, objective);
    }
    const construction = objective.objectiveVersion === CONSTRUCTION_OBJECTIVE
        ? inspectConstruction(state.board, objective.targetHeight) : undefined;
    const { holes, center } = construction ?? extractFeatures(state.board, objective.targetHeight);
    return measureBoardUtility(state.board, objective.targetHeight, {
        success: Number(status === "success"), topOut: Number(status === "game_over"), holes, center,
        objectiveVersion: objective.objectiveVersion, construction,
    });
}
