import { chooseBeamPlacement } from "./beam-search.js";
import { chooseGreedyPlacement } from "./greedy-agent.js";
import { createRandomAgent } from "./random-agent.js";

export const AGENT_NAMES = Object.freeze(["greedy", "beam", "random"]);

export function createAgent(agent, seed, options) {
    if (agent === "greedy") return state => chooseGreedyPlacement(state, options);
    if (agent === "beam") return state => chooseBeamPlacement(state, options);
    if (agent === "random") return createRandomAgent(seed);
    throw new RangeError('agent must be "greedy", "beam", or "random"');
}
