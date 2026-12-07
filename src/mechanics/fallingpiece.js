import { Game } from "../main.js";
import { spawnPose } from "./piece-rules.js";

export class Falling {
    piece = null;
    location = [];
    moved = false;
    rotation = 0;

    spawn(piece) {
        const { coords, location, rotation } = spawnPose(piece, Game.settings.game.kicktable);
        Game.board.addMinos("A " + piece.name, coords, [0, 0]);
        this.rotation = rotation;
        this.location = location;
        this.piece = piece;
        Game.pixi.setRotationCenterPos(this.location, this.piece.name);
        Game.pixi.setBagPos(Game.stats.pieceCount)

        if (Game.settings.volume.pieceSFX) Game.sounds.playSound(Game.bag.queue[0]); // play NEXT piece sfx
    }

    updateLocation([dx, dy]) {
        this.location = [
            this.location[0] + dx,
            this.location[1] + dy,
        ];
        if (dx != 0 || dy != 0) {
            this.moved = true;
            Game.pixi.setRotationCenterPos(this.location, this.piece.name);
        }
    }


}
