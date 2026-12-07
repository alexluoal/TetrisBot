import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { test } from "node:test";
import { BotAPI } from "../src/bot-api.js";
import { chooseGreedyPlacement } from "../src/bot/greedy-agent.js";
import { createPlacementMovement, getSpawnPose, tracePlacement } from "../src/bot/placement-search.js";
import { KICKS } from "../src/data/kicks.js";
import { DEFAULT_SETTINGS } from "../src/data/defaultSettings.js";
import { findRotation } from "../src/mechanics/piece-rules.js";
import { PieceBag } from "../src/mechanics/piece-bag.js";
import { PIECES } from "../src/data/pieces.js";
import { createTrainingEnvironment } from "../training/environment.js";
import { runEpisode } from "../training/run-episode.js";
import { readBotModel } from "../src/bot/neural-model.js";

// Use the game's real engine modules while replacing browser startup and rendering.
const mainURL = new URL("../src/main.js", import.meta.url).href;
const hooks = registerHooks({
    load(url, context, nextLoad) {
        if (url === mainURL) {
            return {
                format: "module",
                source: "export const Game = {}; export let Bot; export function setBot(bot) { Bot = bot; } export function clearSplash() {}",
                shortCircuit: true,
            };
        }
        return nextLoad(url, context);
    },
});
const { Game, setBot } = await import(mainURL);
const { GameClass } = await import("../src/game.js");
hooks.deregister();

const elements = new Map();
globalThis.document = {
    getElementById(id) {
        if (!elements.has(id)) {
            elements.set(id, { value: 0, open: false, style: {}, close() { this.open = false; } });
        }
        return elements.get(id);
    },
    body: { style: {} },
};

const { Board } = await import("../src/mechanics/board.js");
const { Controls } = await import("../src/movement/controls.js");
const { Mechanics } = await import("../src/mechanics/mechanics.js");
const { Movement } = await import("../src/movement/movement.js");
const { Replay } = await import("../src/features/replays.js");

function noEffects(overrides = {}) {
    return new Proxy(overrides, { get: (target, key) => target[key] ?? (() => {}) });
}

function setup() {
    const game = Object.assign(Game, new GameClass());
    Object.setPrototypeOf(game, GameClass.prototype);
    Object.assign(game, {
        settings: structuredClone(DEFAULT_SETTINGS),
        board: new Board(),
        controls: new Controls(),
        mechanics: new Mechanics(),
        movement: new Movement(),
        replay: new Replay(),
        menuactions: noEffects(),
        modes: noEffects(),
        renderer: noEffects(),
        sounds: noEffects(),
        boardeffects: noEffects(),
        animations: noEffects(),
        particles: noEffects(),
        profilestats: noEffects(),
        modals: {
            open: false,
            closing: false,
            openModal(id) {
                this.open = true;
                document.getElementById(id).open = true;
            },
        },
        pixi: noEffects({
            app: {
                ticker: {
                    addOnce(callback) {
                        queueMicrotask(() => {
                            game.replay.tick();
                            game.controls.runKeyQueue(game.stats.time * 1000);
                            callback();
                        });
                    },
                },
            },
        }),
    });
    document.getElementById("gameEnd").close();
    return new BotAPI(game);
}

function placeFixture(bot, name, location, rotation, cells) {
    Game.board.resetBoard();
    for (const [x, y, color = "G"] of cells) Game.board.setValue([x, y], `S ${color}`);
    const piece = PIECES.find(piece => piece.name === name);
    Object.assign(Game.falling, { piece, location, rotation });
    Game.board.addMinos(`A ${name}`, Game.board.pieceToCoords(piece[`shape${rotation}`], location), [0, 0]);
    Game.mechanics.spawnOverlay();
    return bot.observe();
}

test("collision, kick priority, and rotation failure share the game's piece rules", () => {
    const t = PIECES.find(piece => piece.name === "t");
    const kick = findRotation(t, [-1, 2], 1, -1, "SRS+", () => false);
    assert.deepEqual(kick.offset, [1, 0]);
    const count = KICKS["SRS+"].kicks["10"].length;
    const obstacle = (x, y) => x === 5 && y === 4;
    const obstacleKick = findRotation(t, [4, 2], 0, 1, "SRS+", obstacle);
    assert.equal(obstacleKick.offset[0], -1);
    assert.equal(findRotation(t, [4, 2], 0, 1, "SRS+", () => true), null);
    assert.equal(KICKS["SRS+"].kicks["10"].length, count);

    const board = Array.from({ length: 40 }, () => Array(10).fill(null));
    const movement = createPlacementMovement(board, "SRS+");
    const o = getSpawnPose("o", "SRS+");
    let pose = o;
    while (movement.move(pose, "left")) pose = movement.move(pose, "left");
    assert.equal(pose.location[0], 0);
    assert.equal(movement.move(pose, "left"), null);
    while (movement.move(pose, "right")) pose = movement.move(pose, "right");
    assert.equal(pose.location[0], 8);
    assert.equal(movement.move(pose, "right"), null);
    board[21][3] = "G";
    assert.equal(movement.move(o, "left"), null);
    assert.equal(movement.move(o, "hardDrop").location[1], 0);
});

test("BFS reaches under an overhang, excludes sealed cells, and executes a real kick", async () => {
    const bot = setup();
    bot.resetPlacementGame(467);
    let state = placeFixture(bot, "o", [4, 21], 0, [[1, 3], [2, 3]]);
    const tucked = bot.getReachablePlacements(state).find(p => !p.useHold && p.location.join() === "1,0");
    assert.ok(tucked.actions.includes("down"));
    await bot.executePlacement(tucked);

    bot.resetPlacementGame(467);
    state = placeFixture(bot, "o", [4, 21], 0, [[0, 2], [1, 2], [2, 2], [2, 1], [2, 0]]);
    assert.ok(!bot.getReachablePlacements(state).some(p => !p.useHold && p.location.join() === "0,0"));

    bot.resetPlacementGame(467);
    state = placeFixture(bot, "t", [-1, 5], 1, []);
    const kicked = bot.getReachablePlacements(state).find(p => p.actions.join() === "rotateCCW,hardDrop");
    assert.deepEqual(tracePlacement(state, kicked).steps[0].pose.location, [0, 5]);
    await bot.executePlacement(kicked);
});

test("simulation clears rows without mutation and detects a blocked next spawn", async () => {
    const bot = setup();
    bot.resetPlacementGame(467);
    const fillRow = y => Array.from({ length: 10 }, (_, x) => [x, y]).filter(([x]) => x !== 4 && x !== 5);
    let state = placeFixture(bot, "o", [4, 21], 0, [...fillRow(0), ...fillRow(1), [0, 2, "j"]]);
    const placement = bot.getReachablePlacements(state)[0];
    const before = structuredClone(state);
    const predicted = bot.simulatePlacement(state, placement);
    assert.deepEqual(state, before);
    assert.deepEqual(bot.observe(), before);
    assert.deepEqual(predicted.clearedRows, [1, 0]);
    assert.equal(predicted.board[0][0], "j");
    assert.equal(predicted.stats.lines, 2);
    assert.deepEqual((await bot.executePlacement(placement)).board, predicted.board);

    bot.resetPlacementGame(467);
    const [x, y] = getSpawnPose(Game.bag.queue[0], "SRS+").coords[0];
    state = placeFixture(bot, "o", [0, 21], 0, [[x, y, "j"]]);
    const drop = bot.getReachablePlacements(state)[0];
    assert.equal(bot.simulatePlacement(state, drop).endReason, "Blockout");
    const result = await bot.executePlacement(drop);
    assert.equal(result.endReason, "Blockout");
    assert.equal(result.current, null);
    assert.equal(document.getElementById("gameEnd").open, false);
    assert.equal(Game.modals.open, false);
    assert.equal(Game.replay.state, "idle");
    assert.equal(bot.resetPlacementGame(467).ended, false);
    assert.equal(Game.modals.open, false);

    state = placeFixture(bot, "o", [0, 21], 0, [[x, y]]);
    const garbageBlockout = bot.getReachablePlacements(state)[0];
    assert.equal(bot.simulatePlacement(state, garbageBlockout).endReason, "Topout");
    await bot.executePlacement(garbageBlockout);

    bot.resetPlacementGame(467);
    Game.settings.game.allowLockout = true;
    state = placeFixture(bot, "o", [0, 21], 0, [[0, 19]]);
    const lockout = bot.getReachablePlacements(state)[0];
    assert.equal(bot.simulatePlacement(state, lockout).endReason, "Lockout");
    await bot.executePlacement(lockout);
});

test("a regular game still shows the game-over dialog", () => {
    const bot = setup();
    bot.reset(467);
    Game.endGame("Topout");
    assert.equal(bot.observe().ended, true);
    assert.equal(document.getElementById("gameEnd").open, true);
});

test("single-cell down, seeded reset, and both hold cases match the live engine", async () => {
    const bot = setup();
    const first = bot.resetPlacementGame(467);
    const second = bot.resetPlacementGame(467);
    assert.deepEqual(first.current, second.current);
    assert.deepEqual(first.next, second.next);
    const down = await bot.act("down");
    assert.equal(down.current.location[1], second.current.location[1] - 1);
    assert.equal(Game.gravityTimer, null);

    for (const emptyHold of [true, false]) {
        const state = bot.observe();
        assert.equal(state.hold === null, emptyHold);
        const placement = bot.getReachablePlacements(state).find(p => p.useHold);
        assert.equal(placement.piece, emptyHold ? state.next[0] : state.hold);
        const simulated = bot.simulatePlacement(state, placement);
        const actual = await bot.executePlacement(placement);
        assert.equal(actual.hold, state.current.name);
        assert.deepEqual(actual.current, simulated.current);
        assert.deepEqual(actual.next.slice(0, simulated.next.length), simulated.next);
    }
});

test("placement mode defaults to 14-bag independently of normal settings and records its replay bag", () => {
    const bot = setup();
    Game.settings.game.randomiser = "7-bag";
    const state = bot.resetPlacementGame(467);
    const bag = new PieceBag(467, "14-bag");
    const draws = Array.from({ length: 28 }, () => bag.cycleNext().name);
    assert.deepEqual([state.current.name, ...state.next], draws.slice(0, 6));
    for (let i = 0; i < 28; i += 14) {
        assert.deepEqual(draws.slice(i, i + 14).sort(), [..."iijjlloossttzz"]);
    }
    assert.equal(state.rules.randomiser, "14-bag");
    assert.equal(Game.settings.game.randomiser, "7-bag");
    assert.equal(JSON.parse(Game.replay.saveReplay()).settings.randomiser, "14-bag");
    assert.equal(bot.resetPlacementGame(467, { randomiser: "7-bag" }).rules.randomiser, "7-bag");
    assert.equal(bot.reset(467).rules.randomiser, "7-bag");
});

test("executor rejects a stale path before sending input and aborts on pose divergence", async () => {
    const bot = setup();
    const state = bot.resetPlacementGame(467);
    const placement = bot.getReachablePlacements(state).find(p => !p.useHold && p.actions[0] === "left");
    await bot.act("right");
    await assert.rejects(bot.executePlacement(placement), /declared target|no longer legal/);
    assert.equal(bot.observe().stats.pieces, 0);

    bot.resetPlacementGame(467);
    // Simulate one extra input reaching the game queue during the first planned action.
    Game.controls.keyDownQueue.push("rightKey");
    await assert.rejects(bot.executePlacement(placement), /diverged after left/);
    assert.equal(bot.observe().stats.pieces, 0);
});

test("simulation cannot draw beyond the original preview", () => {
    const bot = setup();
    let state = bot.resetPlacementGame(467);
    const visible = [state.current.name, ...state.next];
    for (const name of visible) {
        assert.equal(state.current.name, name);
        const placement = bot.getReachablePlacements(state)[0];
        state = bot.simulatePlacement(state, placement);
    }
    assert.equal(state.current, null);
    assert.equal(state.ended, false);
    assert.deepEqual(bot.getReachablePlacements(state), []);
});

test("BotAPI scores a simulated setup and recognizes the same live outcome", async () => {
    const bot = setup();
    bot.resetPlacementGame(467);
    const cells = [];
    for (const x of [0, 1, 2, 7, 8, 9]) {
        for (let y = 0; y < 4; y++) {
            if (x > 1 || y < 2) cells.push([x, y, "t"]);
        }
    }
    const state = placeFixture(bot, "o", [0, 21], 0, cells);
    assert.equal(bot.getEpisodeStatus(), "in_progress");
    const placement = bot.getReachablePlacements(state)[0];
    const predicted = bot.simulatePlacement(state, placement);
    assert.ok(bot.evaluateBoard(predicted.board) > bot.evaluateBoard());
    assert.equal(bot.getEpisodeStatus(predicted), "success");

    await bot.executePlacement(placement);
    assert.equal(bot.getEpisodeStatus(), "success");
    assert.equal(bot.evaluateBoard(), 0);
});

test("greedy chooses the highest-scoring reachable board without moving the live piece", () => {
    const bot = setup();
    const state = bot.resetPlacementGame(467);
    const scores = bot.getReachablePlacements(state).map(move => bot.evaluateBoard(bot.simulatePlacement(state, move).board));
    const choice = chooseGreedyPlacement(state);
    const after = bot.simulatePlacement(state, choice);
    assert.equal(bot.evaluateBoard(after.board), Math.max(...scores));
    assert.deepEqual(bot.observe(), state);
    assert.ok(chooseGreedyPlacement(state, { maxPieces: 1 }));
    assert.equal(chooseGreedyPlacement(after, { maxPieces: 1 }), null);
});

test("greedy prioritizes a completed setup and avoids a blocked spawn on a tied board score", () => {
    const bot = setup();
    bot.resetPlacementGame(467);
    const weights = { height: 0, balance: 0, roughness: 0, holes: 0, center: 0 };
    const cells = [];
    for (const x of [0, 1, 2, 7, 8, 9]) {
        for (let y = 0; y < 4; y++) {
            if (x > 1 || y < 2) cells.push([x, y, "t"]);
        }
    }
    let state = placeFixture(bot, "o", [4, 21], 0, cells);
    const win = chooseGreedyPlacement(state, { weights, maxPieces: 1 });
    assert.equal(bot.getEpisodeStatus(bot.simulatePlacement(state, win), { maxPieces: 1 }), "success");

    Game.bag.queue[0] = "t";
    state = placeFixture(bot, "o", [4, 21], 0, [[4, 19, "j"]]);
    assert.equal(bot.simulatePlacement(state, bot.getReachablePlacements(state)[0]).ended, true);
    assert.equal(bot.simulatePlacement(state, chooseGreedyPlacement(state, { weights })).ended, false);
});

test("browser entry point runs each baseline and agrees with the headless beam agent", async t => {
    const bot = setup();
    setBot(bot);
    globalThis.window = { location: { search: "" } };
    t.mock.method(console, "log", () => {});
    await import("../src/bot.js");

    const totals = {};
    for (const agent of ["greedy", "random"]) {
        let successes = 0;
        let totalScore = 0;
        for (let i = 0; i < 20; i++) {
            const seed = 467 + i * 7919;
            const result = await window.startTetrisBot({ agent, seed });
            assert.equal(result.agent, agent);
            assert.equal(result.state.seed, seed);
            assert.equal(result.status, bot.getEpisodeStatus(result.state));
            successes += Number(result.status === "success");
            totalScore += bot.evaluateBoard(result.state.board);
        }
        totals[agent] = { successes, meanScore: totalScore / 20 };
    }

    const defaultRun = await window.startTetrisBot({ seed: 467, maxPieces: 3 });
    assert.equal(defaultRun.agent, "beam");
    assert.equal(defaultRun.state.rules.randomiser, "14-bag");
    assert.equal(defaultRun.status, "piece_limit");
    assert.equal(defaultRun.state.stats.pieces, 3);
    assert.deepEqual(defaultRun.state.board, runEpisode({ agent: "beam", seed: 467, maxPieces: 3 }).state.board);
    const beamOptions = { agent: "beam", seed: 467, maxPieces: 4, depth: 2, beamWidth: 5 };
    const live = await window.startTetrisBot(beamOptions);
    const headless = runEpisode(beamOptions);
    assert.equal(live.status, headless.metrics.status);
    assert.deepEqual(live.state.board, headless.state.board);
    assert.deepEqual(live.state.next, headless.state.next);

    const weights = { height: 0, balance: 0, roughness: 0, holes: 0, center: 0 };
    const config = { agent: "greedy", maxPieces: 3, targetHeight: 4, depth: 2, beamWidth: 10 };
    const fetchModel = t.mock.method(globalThis, "fetch", async () =>
        Response.json({ version: 1, weights, config }));
    const focusNotice = document.getElementById("nofocus");
    focusNotice.style.display = "block";
    const loaded = await window.startTetrisBot({ model: "./models/best-weights.json", seed: 467 });
    assert.equal(fetchModel.mock.calls[0].arguments[0], "./models/best-weights.json");
    assert.deepEqual(loaded.state.board, runEpisode({ ...config, weights, seed: 467 }).state.board);
    assert.equal(loaded.state.rules.randomiser, "14-bag");
    assert.equal(loaded.agent, "greedy");
    const legacyBag = await window.startTetrisBot({ model: "./models/best-weights.json", seed: 467, randomiser: "7-bag" });
    assert.equal(legacyBag.state.rules.randomiser, "7-bag");
    const neuralReport = JSON.parse(readFileSync(new URL("../models/neural-model.json", import.meta.url), "utf8"));
    fetchModel.mock.mockImplementation(async () => Response.json(neuralReport));
    const neural = await window.startTetrisBot({ model: "./models/neural-model.json", seed: 467, maxPieces: 3 });
    const neuralHeadless = runEpisode({ ...readBotModel(neuralReport), seed: 467, maxPieces: 3 });
    assert.deepEqual(neural.state.board, neuralHeadless.state.board);
    assert.equal(neural.status, neuralHeadless.metrics.status);
    const residualReport = JSON.parse(readFileSync(new URL("../models/residual-model.json", import.meta.url), "utf8"));
    fetchModel.mock.mockImplementation(async () => Response.json(residualReport));
    const residual = await window.startTetrisBot({ model: "./models/residual-model.json", seed: 467, maxPieces: 3 });
    const residualHeadless = runEpisode({ ...readBotModel(residualReport), seed: 467, maxPieces: 3 });
    assert.deepEqual(residual.state.board, residualHeadless.state.board);
    assert.equal(residual.status, residualHeadless.metrics.status);
    const constructionReport = JSON.parse(readFileSync(new URL("../models/construction-residual.json", import.meta.url), "utf8"));
    fetchModel.mock.mockImplementation(async () => Response.json(constructionReport));
    const constructionOptions = { seed: 467, alpha: 0.5 };
    const construction = await window.startTetrisBot({ model: "./models/construction-residual.json", ...constructionOptions });
    const constructionHeadless = runEpisode({ ...readBotModel(constructionReport), ...constructionOptions });
    assert.deepEqual(construction.state.board, constructionHeadless.state.board);
    assert.equal(construction.status, constructionHeadless.metrics.status);
    assert.equal(constructionHeadless.metrics.objective_version, 2);
    assert.equal(focusNotice.style.display, "none");
    assert.ok(totals.greedy.meanScore > totals.random.meanScore);
    t.diagnostic(JSON.stringify(totals));
});

test("400 seeded placements match the game engine across all kick tables", async () => {
    const bot = setup();
    const tables = Object.keys(KICKS);
    let random = 467;
    let ended = 0;
    for (let i = 0; i < 400; i++) {
        if (i === 0 || Game.ended || i % 50 === 0) {
            if (Game.ended) ended++;
            Game.settings.game.kicktable = tables[Math.floor(i / 50) % tables.length];
            bot.resetPlacementGame(i + 467);
        }
        const state = bot.observe();
        const placements = bot.getReachablePlacements(state);
        assert.ok(placements.length > 0);
        random = (random * 16807) % 2147483647;
        const placement = placements[random % placements.length];
        const predicted = bot.simulatePlacement(state, placement);
        const actual = await bot.executePlacement(placement);
        assert.deepEqual(actual.board, predicted.board);
    }
    assert.ok(ended > 0);
});

test("headless and live placement games agree across seeded bag refill, hold, and top-out", async () => {
    const bot = setup();
    let checked = 0;
    let topOuts = 0;
    const mechanics = ({ board, current, next, hold, canHold, ended, endReason, stats }) =>
        ({ board, current, next, hold, canHold, ended, endReason, pieces: stats.pieces, lines: stats.lines });

    for (const [seed, randomiser, kickTable] of [[467, "14-bag", "SRS+"], [467, "7-bag", "SRS+"], [8386, "tgm", "ARS"], [16305, "7+x-bag", "NRS"]]) {
        Game.settings.game.randomiser = randomiser;
        Game.settings.game.kicktable = kickTable;
        const environment = createTrainingEnvironment({ seed, randomiser, kickTable });
        let live = bot.resetPlacementGame(seed, { randomiser });
        let headless = environment.observe();
        assert.deepEqual(mechanics(headless), mechanics(live));

        while (!live.ended && live.stats.pieces < 100) {
            const placements = environment.getReachablePlacements();
            const move = placements[(checked * 1129 + 37) % placements.length];
            headless = environment.step(move);
            live = await bot.executePlacement(move);
            assert.deepEqual(mechanics(headless), mechanics(live));
            checked++;
        }
        topOuts += Number(live.ended);
    }
    assert.ok(checked >= 30);
    assert.ok(topOuts > 0);
});
