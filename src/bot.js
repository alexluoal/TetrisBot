import { Bot } from "./main.js";
import { AGENT_NAMES, createAgent } from "./bot/agents.js";
import { getEpisodeStatus } from "./bot/objective.js";
import { readBotModel, validateAlpha } from "./bot/neural-model.js";

let activeRun = null;

async function runBot({ model, seed, ...overrides } = {}) {
    if (activeRun) return;

    const run = { stopRequested: false };
    activeRun = run;

    try {
        let settings = {};
        if (model !== undefined) {
            const response = await fetch(model);
            if (!response.ok) throw new Error(`Could not load heuristic model: HTTP ${response.status}`);
            settings = readBotModel(await response.json());
        }
        if (run.stopRequested) return;
        const { agent = "beam", ...options } = { ...settings, ...overrides };
        if (options.residualScore) {
            if (settings.correctionLimit !== undefined) options.correctionLimit = settings.correctionLimit;
            validateAlpha(options.alpha, options.correctionLimit);
            if (settings.teacher) options.weights = settings.teacher.weights;
        }
        if (!AGENT_NAMES.includes(agent)) throw new RangeError(`Unknown agent: ${agent}`);
        let state = Bot.resetPlacementGame(seed, { randomiser: options.randomiser });
        const choosePlacement = createAgent(agent, state.seed, options);
        let status = getEpisodeStatus(state, options);

        while (!run.stopRequested && status === "in_progress") {
            const placement = choosePlacement(state);
            if (!placement) {
                status = "no_placements";
                break;
            }

            state = await Bot.executePlacement(placement);
            status = getEpisodeStatus(state, options);

            // Leave a few frames between pieces so the moves are visible.
            if (!run.stopRequested && status === "in_progress") {
                state = await Bot.waitFrames(3);
                status = getEpisodeStatus(state, options);
            }
        }
        if (status === "in_progress" && run.stopRequested) status = "stopped";

        const result = { agent, status, state };
        console.log("Bot stopped:", result);
        return result;
    } finally {
        activeRun = null;
    }
}

function stopBot() {
    if (activeRun) activeRun.stopRequested = true;
}

window.startTetrisBot = runBot;
window.stopTetrisBot = stopBot;

// Automatically start when the URL contains ?bot=1
if (new URLSearchParams(window.location.search).has("bot")) {
    runBot().catch(error => {
        console.error("Bot failed:", error);
    });
}
