import { DEFAULT_SETTINGS } from "../src/data/defaultSettings.js";
import { KICKS } from "../src/data/kicks.js";
import { DEFAULT_PLACEMENT_RANDOMISER, PieceBag } from "../src/mechanics/piece-bag.js";
import { BOARD_HEIGHT, BOARD_WIDTH, PLACEMENT_PREVIEW_COUNT } from "../src/mechanics/piece-rules.js";
import { getReachablePlacements, getSpawnPose, tracePlacement } from "../src/bot/placement-search.js";
import { simulatePlacementTrace } from "../src/bot/simulator.js";

export function createTrainingEnvironment({
    seed,
    randomiser = DEFAULT_PLACEMENT_RANDOMISER,
    kickTable = DEFAULT_SETTINGS.game.kicktable,
    allowHold = DEFAULT_SETTINGS.game.allowHold,
    allowLockout = DEFAULT_SETTINGS.game.allowLockout,
} = {}) {
    if (!Number.isSafeInteger(seed)) throw new RangeError("Training requires a safe integer seed");
    if (!Object.hasOwn(KICKS, kickTable)) throw new RangeError(`Unknown kick table: ${kickTable}`);

    const bag = new PieceBag(seed, randomiser);
    const firstPiece = bag.cycleNext();
    const preview = () => bag.getFirstN(PLACEMENT_PREVIEW_COUNT).map(piece => piece.name);
    let state = {
        apiVersion: 1,
        phase: "ready",
        started: false,
        ended: false,
        endReason: null,
        rules: { placementMode: true, randomiser: bag.type, kickTable, allowHold, allowLockout },
        board: Array.from({ length: BOARD_HEIGHT }, () => Array(BOARD_WIDTH).fill(null)),
        current: getSpawnPose(firstPiece.name, kickTable),
        next: preview(),
        hold: null,
        canHold: allowHold,
        seed: bag.genseed,
        stats: { pieces: 0, lines: 0 },
    };

    return {
        observe() {
            return structuredClone(state);
        },
        getReachablePlacements() {
            return getReachablePlacements(state);
        },
        step(placement) {
            const trace = tracePlacement(state, placement);
            const after = simulatePlacementTrace(state, trace);

            // An empty hold draws a piece immediately. A blocked next spawn draws nothing.
            if (placement.useHold && state.hold === null) bag.cycleNext();
            if (!after.ended) bag.cycleNext();
            state = { ...after, next: preview() };
            return structuredClone(state);
        },
    };
}
