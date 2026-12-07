import { RNG } from "../mechanics/piece-bag.js";
import { getReachablePlacements } from "./placement-search.js";

export function createRandomAgent(seed) {
    // A separate reproducible stream keeps placement choices independent of bag draws.
    const random = new RNG((seed ^ 0x5bd1e995) >>> 0);
    return state => random.pick(getReachablePlacements(state));
}
