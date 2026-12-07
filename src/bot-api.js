import { getReachablePlacements } from "./bot/placement-search.js";
import { simulatePlacement } from "./bot/simulator.js";
import { executePlacement } from "./bot/placement-executor.js";
import { evaluateBoard } from "./bot/evaluator.js";
import { getEpisodeStatus } from "./bot/objective.js";

const CONTROL_ACTIONS = Object.freeze({
    left: "leftKey",
    right: "rightKey",
    rotateCW: "cwKey",
    rotateCCW: "ccwKey",
    rotate180: "rotate180Key",
    hardDrop: "hdKey",
    softDrop: "sdKey",
    hold: "holdKey",
    down: "stepDownKey",
});

const PIECES = ["i", "j", "l", "o", "s", "t", "z"];

export class BotAPI {
    #game;
    #executingPlacement = false;

    constructor(game) {
        this.#game = game;
    }

    /**
     * Return a JSON-serializable snapshot with no mutable Game references.
     *
     * Board coordinates are [x, y]:
     * - x: 0..9 from left to right
     * - y: 0..39 from bottom to top
     */
    observe() {
        const game = this.#game;
        const activeCoords = game.board.getMinos("A").map(coord => [...coord]);

        const board = game.board.boardState.map(row =>
            row.map(cell => {
                const tags = cell.split(" ").filter(Boolean);

                // Exclude active piece, shadow, and spawn overlays.
                if (!tags.includes("S")) return null;
                if (tags.includes("G")) return "G";

                return PIECES.find(piece => tags.includes(piece)) ?? "X";
            })
        );

        return {
            apiVersion: 1,

            phase: this.#getPhase(),
            started: game.started,
            ended: game.ended,
            endReason: game.endReason,
            rules: {
                placementMode: game.placementMode,
                randomiser: game.bag.type,
                kickTable: game.settings.game.kicktable,
                allowHold: game.settings.game.allowHold,
                allowLockout: game.settings.game.allowLockout,
            },

            board,
            current: activeCoords.length > 0 && game.falling.piece
                ? {
                    name: game.falling.piece.name,
                    rotation: game.falling.rotation,
                    location: [...game.falling.location],
                    coords: activeCoords,
                }
                : null,

            next: game.bag.getFirstN(game.placementMode ? game.previewCount : 6).map(piece => piece.name),
            hold: game.hold.piece?.name ?? null,
            canHold:
                game.settings.game.allowHold &&
                !game.hold.occured,

            seed: game.bag.genseed,

            stats: {
                time: game.stats.time,
                score: game.stats.score,
                lines: game.stats.clearlines,
                pieces: game.stats.pieceCount,
                attack: game.stats.attack,
                combo: game.stats.combo,
                backToBack: game.stats.btbCount,
            },
        };
    }

    /**
     * Tap an action for one game tick.
     *
     * Suitable for movement, rotation, hold, and hard drop.
     * For soft drop, use press()/release() because it is a held action.
     */
    async act(action) {
        if (action === "softDrop") {
            throw new Error(
                'softDrop is held input; use press("softDrop") and release("softDrop")'
            );
        }

        const control = this.#getControl(action);
        this.#assertCanAct();

        this.#startIfNeeded();
        this.#game.controls.keyDownQueue.push(control);

        // These controls otherwise enter DAS/ARR held state.
        if (action === "left" || action === "right") {
            this.#game.controls.keyUpQueue.push(control);
        }

        this.#game.stats.inputs++;
        await this.#nextTick();

        return this.observe();
    }

    async press(action) {
        const control = this.#getControl(action);
        this.#assertCanAct();

        this.#startIfNeeded();
        this.#game.controls.keyDownQueue.push(control);
        this.#game.stats.inputs++;

        await this.#nextTick();
        return this.observe();
    }

    async release(action) {
        const control = this.#getControl(action);
        this.#game.controls.keyUpQueue.push(control);

        await this.#nextTick();
        return this.observe();
    }

    /**
     * Start a fresh game.
     */
    reset(seed = undefined) {
        return this.#resetGame(seed, false);
    }

    resetPlacementGame(seed = undefined, { randomiser } = {}) {
        return this.#resetGame(seed, true, randomiser);
    }

    getReachablePlacements(state = this.observe()) {
        return getReachablePlacements(state);
    }

    simulatePlacement(state, placement) {
        return simulatePlacement(state, placement);
    }

    evaluateBoard(board = this.observe().board, weights, targetHeight, objectiveVersion) {
        return evaluateBoard(board, weights, targetHeight, objectiveVersion);
    }

    getEpisodeStatus(state = this.observe(), options) {
        return getEpisodeStatus(state, options);
    }

    async executePlacement(placement) {
        if (this.#executingPlacement) throw new Error("A placement is already executing");
        this.#executingPlacement = true;
        try {
            return await executePlacement(this, placement);
        } finally {
            this.#executingPlacement = false;
        }
    }

    #resetGame(seed, placementMode, randomiser) {
        if (this.#executingPlacement) throw new Error("Wait for the current placement to finish before resetting");
        if (seed !== undefined && !Number.isSafeInteger(seed)) {
            throw new TypeError("seed must be a safe integer");
        }

        // Dismiss the game-over screen when restarting.
        const gameEndDialog = document.getElementById("gameEnd");

        if (gameEndDialog?.open) {
            if (this.#game.modals.closing) throw new Error("Wait for the game-over dialog to finish closing");
            gameEndDialog.close();
            this.#game.modals.open = false;
            this.#game.modals.closing = false;
            this.#game.sounds.toggleSongMuffle(false);
        }

        if (this.#game.modals.open || this.#game.modals.closing) {
            throw new Error("Close the current game dialog before resetting");
        }
        if (this.#game.replay.state === "replaying" || this.#game.replay.state === "paused") {
            throw new Error("Exit replay playback before resetting");
        }
        this.#game.startGame(seed, placementMode, randomiser);
        return this.observe();
    }

    async waitFrames(count = 1) {
        if (!Number.isInteger(count) || count < 1) {
            throw new TypeError("count must be a positive integer");
        }

        for (let frame = 0; frame < count; frame++) {
            await this.#nextTick();
        }

        return this.observe();
    }

    #getControl(action) {
        const control = Object.hasOwn(CONTROL_ACTIONS, action) ? CONTROL_ACTIONS[action] : undefined;

        if (!control) {
            throw new RangeError(
                `Unknown action "${action}". Valid actions: ` +
                Object.keys(CONTROL_ACTIONS).join(", ")
            );
        }

        return control;
    }

    #assertCanAct() {
        const game = this.#game;

        if (game.ended) {
            throw new Error("The game has ended; call reset()");
        }

        if (!game.board.getMinos("A").length) throw new Error("There is no active piece");
        if (game.replay.state === "replaying" || game.replay.state === "paused") {
            throw new Error("Input is unavailable during replay playback");
        }

        if (game.modals.open || game.modals.closing) {
            throw new Error("Input is unavailable while a modal is open");
        }

        if (game.mechanics.locking.clearDelay !== null) {
            throw new Error("Input is unavailable during line-clear delay");
        }
    }

    #startIfNeeded() {
        if (!this.#game.started) {
            this.#game.movement.startTimers();
        }
    }

    #getPhase() {
        const game = this.#game;

        if (game.ended) return "ended";
        if (game.mechanics.locking.clearDelay !== null) return "clearing";
        if (game.board.getMinos("A").length === 0) return "spawning";
        if (!game.started) return "ready";
        return "playing";
    }

    #nextTick() {
        return new Promise(resolve => {
            this.#game.pixi.app.ticker.addOnce(() => resolve());
        });
    }
}
