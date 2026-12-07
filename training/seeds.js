import { RNG } from "../src/mechanics/piece-bag.js";

export const SEED_SPLITS = Object.freeze({ train: 700, validation: 150, test: 150 });

// Keep this generator and seed fixed so experiment partitions stay reproducible.
export function getSeedSplits() {
    const random = new RNG(467);
    const seen = new Set();
    return Object.fromEntries(Object.entries(SEED_SPLITS).map(([split, count]) => {
        const seeds = [];
        while (seeds.length < count) {
            const seed = random.next();
            if (seen.has(seed)) continue;
            seen.add(seed);
            seeds.push(seed);
        }
        return [split, seeds];
    }));
}
