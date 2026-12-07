import { Game } from "../main.js";
import { getPiece, PieceBag } from "./piece-bag.js";

export { getPiece, randomisers, RNG } from "./piece-bag.js";

export class Bag extends PieceBag {
    constructor(seed = null, randomiser = Game.settings.game.randomiser) {
        super(seed, randomiser);
        this.stride = seed == null && !Game.placementMode && Game.settings.game.stride;
    }

    getQueue() {
        return Game.falling.piece.name + this.getFirstN(6).map(piece => piece.name).join("");
    }

    updateQueue(value) {
        this.setQueue([...value].filter(name => name !== "G" && getPiece(name)));
        Game.renderer.updateNext();
        Game.mechanics.locking.clearLockDelay();
        Game.board.MinoToNone("A");
        Game.mechanics.isTspin = false;
        Game.mechanics.isAllspin = false;
        Game.mechanics.isMini = false;
        Game.mechanics.spawnPiece(this.cycleNext());
        Game.history.save();
    }

    cycleNext(start = false) {
        const piece = super.cycleNext();
        if (this.stride && start && ["o", "s", "z"].includes(piece.name)) {
            Game.bag = new Bag();
            return Game.bag.cycleNext(true);
        }
        return piece;
    }
}
