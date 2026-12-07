import { Bag, getPiece } from "./mechanics/randomisers.js";
import { Board } from "./mechanics/board.js";
import { Controls } from "./movement/controls.js";
import { Hold } from "./mechanics/hold.js";
import { Mechanics } from "./mechanics/mechanics.js";
import { MenuActions } from "./menus/menuactions.js";
import { ModalActions } from "./menus/modals.js";
import { Movement } from "./movement/movement.js";
import { Renderer } from "./display/renderer.js";
import { Settings } from "./features/settings.js";
import { Sounds } from "./features/sounds.js";
import { Falling } from "./mechanics/fallingpiece.js";
import { GameStats } from "./features/stats.js";
import { BoardEditor } from "./features/editboard.js";
import { History } from "./features/history.js";
import { BoardEffects } from "./display/boardEffects.js";
import { ProfileStats } from "./features/profileStats.js";
import { Modes } from "./features/modes.js";
import { Particles } from "./display/particles.js";
import { Zenith, Grandmaster, Puzzle } from "./mechanics/gamemode_extended.js";
import { PixiRender } from "./display/pixirender.js";
import { Animations } from "./display/animations.js";
import { Replay } from "./features/replays.js";
import { Garbage } from "./mechanics/garbage.js";
import { PLACEMENT_PREVIEW_COUNT } from "./mechanics/piece-rules.js";
import { DEFAULT_PLACEMENT_RANDOMISER, validateRandomiser } from "./mechanics/piece-bag.js";

export class GameClass {
    started;
    ended;
    endReason = null;
    placementMode = false;
    gameTimer = false; // is timer running
    survivalTimer = 0; // id of timeout
    gravityTimer = null;
    zenithTimer = false
    grandmasterTimer = 0;
    version = '1.4.4';

    elementReason = document.getElementById("reason");
    elementResult = document.getElementById("result");
    elementGameEndTitle = document.getElementById("gameEndTitle");

    get previewCount() {
        return this.placementMode ? PLACEMENT_PREVIEW_COUNT : this.settings.game.nextPieces;
    }

    async init() {
        this.boardeffects = new BoardEffects();
        this.profilestats = new ProfileStats();
        this.stats = new GameStats();
        this.falling = new Falling();
        this.settings = new Settings();
        this.hold = new Hold();
        this.sounds = new Sounds();
        this.board = new Board();
        this.mechanics = new Mechanics();
        this.menuactions = new MenuActions();
        this.modals = new ModalActions();
        this.movement = new Movement();
        this.renderer = new Renderer();
        this.particles = new Particles();
        this.boardeditor = new BoardEditor();
        this.controls = new Controls();
        this.history = new History();
        this.modes = new Modes();
        this.zenith = new Zenith();
        this.grandmaster = new Grandmaster();
        this.puzzle = new Puzzle();
        this.pixi = new PixiRender();
        this.garbage = new Garbage();
        this.animations = new Animations();
        this.replay = new Replay();

        this.menuactions.loadSettings();
        this.board.resetBoard();
        await this.pixi.init();
        this.modes.loadModes();
        this.renderer.renderStyles();
        this.renderer.setEditPieceColours();
        this.sounds.initSounds();
        this.startGame();
        this.loadStateFromString(new URLSearchParams(window.location.search).get("map"));
        this.menuactions.addRangeListener();
        this.modals.generate.addMenuListeners();
        this.modals.generate.generateGamemodeMenu();
        this.modals.generate.generateStatList();
        this.modals.generate.generateSkinList();
        this.sounds.addMenuSFX();
        this.profilestats.loadPBs();
        this.versionChecker();
    }

    startGame(seed = undefined, placementMode = false, randomiser = placementMode ? DEFAULT_PLACEMENT_RANDOMISER : undefined) {
        if (randomiser !== undefined) validateRandomiser(randomiser);
        this.menuactions.loadSettings();
        this.modes.loadModes();
        this.placementMode = placementMode;
        if (this.placementMode) document.getElementById("nofocus").style.display = "none";
        this.resetState(seed, randomiser);
        this.renderer.renderStyles();
        if (!this.placementMode && this.settings.game.gamemode === 'puzzle') {
            this.puzzle.startNewPuzzle();
        } else {
            this.mechanics.spawnPiece(this.bag.cycleNext(true), true);
        }
        this.history.save();
        this.replay.start();
    }

    stopGameTimers() { //stop all the game's timers
        if (this.gravityTimer) this.gravityTimer.stopAuto();
        this.gameTimer = false;
        clearInterval(this.survivalTimer);
        this.zenithTimer = false;
        clearInterval(this.grandmasterTimer);
        this.mechanics.locking.lockingPause();
        clearTimeout(this.movement.startTimersTimeout);
    }

    endGame(top, bottom = "Better luck next time") {
        if (this.ended || top == undefined) return;
        this.endReason = top;
        const dead = ["Lockout", "Topout", "Blockout"].includes(top); // survival mode end instead of lose
        if (!this.placementMode && this.settings.game.gamemode == 'survival' && dead) {
            this.ended = true;
            return;
        }

        if (top == "Topout" || top == "Blockout" || top == "Lockout") {
            this.sounds.playSound("topout");
            this.sounds.playSound("failure");
        } else {
            this.sounds.playSound("finish");
        }

        if (this.replay.state == "replaying") { // replay ended
            this.ended = true;
            this.modals.openModal("replaysDialog");
            this.replay.stop();
            this.pixi.seekBar.visible = false;
            return;
        }

        this.ended = true;
        this.replay.stop();
        if (!this.placementMode) this.modals.openModal("gameEnd");
        this.stopGameTimers()
        this.elementReason.textContent = top;
        this.elementResult.textContent = bottom;
        this.profilestats.saveSession();
    }

    loadStateFromString(input) {
        if (input) {
            const { board, next, hold } = this.boardeditor.convertFromMap(input);
            this.board.boardState = board;
            this.bag.setQueue(next.split(","));
            this.hold.piece = getPiece(hold);
            this.mechanics.spawnPiece(this.bag.cycleNext());
            this.history.save();
        }
    }

    resetState(seed = undefined, randomiser) {
        this.boardeffects.hasPace = true;
        this.boardeffects.paceCooldown = 0;
        this.pixi.boardAlpha = 1;
        this.pixi.queueAlpha = 1;
        this.renderer.inDanger = false;
        this.started = false;
        this.ended = false;
        this.endReason = null;

        this.board.resetBoard();
        this.mechanics.locking.clearDelay?.stopAuto();
        this.mechanics.locking.clearLockDelay();
        this.controls.resetMovements();
        this.controls.keyDownQueue = [];
        this.controls.keyUpQueue = [];
        this.boardeffects.toggleRainbow(false);
        this.renderer.renderDanger();
        this.particles.clearParticles();
        this.renderer.clearHold();
        this.stopGameTimers();
        this.gravityTimer = null;
        this.animations.resetActionTexts();

        this.bag = new Bag(seed, randomiser);
        this.mechanics = new Mechanics();
        this.garbage = new Garbage();
        this.falling = new Falling();
        this.hold = new Hold();
        this.stats = new GameStats();
        this.history = new History();
        this.zenith = new Zenith();
        this.grandmaster = new Grandmaster();
        // keep this.puzzle

        this.renderer.renderSidebar();
        if (!this.placementMode) this.modes.checkFinished();
        this.stats.updateStats(1);
        this.pixi.updateAlpha(1);
        this.boardeffects.rainbowBoard();
    }

    versionChecker() {
        const userver = window.localStorage.getItem('version');
        document.getElementById('updatetext').style.display = this.version == userver ? "none" : "block";
        window.localStorage.setItem('version', this.version);
    }
}
