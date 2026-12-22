# Credits and licensing

Original additions by shawnYiB are available under the [MIT license](LICENSE). Third-party work retains its own terms.

## Policy

Lattice builds on Glimmer and adapts [GGA Agent v22](https://www.kaggle.com/code/ozertuu/gga-agent-0-429) by Ertuğrul Özer. The public notebook code retains the [Apache License 2.0](licenses/Apache-2.0.txt) and the credits in the notebooks. Our changes cover the offline operator setup, numeric-key parsing, visual controllers, input selection, counter detection, timed pointer sequences, motion prediction, board recognition, move simulation, card memory, startup checks and the export of the sample dispatch by ID.

The notebook builds on [QwenFN](https://www.kaggle.com/code/nihilisticneuralnet/gga-qwenfn-agent), [Thinking Coach, Fast Actor](https://www.kaggle.com/code/kindasomethin/gga-0-399-thinking-coach-fast-actor), [Tong Hui Kang’s sample solvers](https://www.kaggle.com/code/huikang/gga-public-solver) and the [digit-key study](https://www.kaggle.com/code/goodpjw2008/gga-digit-key-fix-lb-noise-study-lb-0-388).

Qwen3.8-Flash-Next weights remain subject to the Qwen Community License 1.0. The setup uses the [W4A16 model with FP8 per-layer embeddings](https://www.kaggle.com/models/dfranzen/albucino-qwen3.8-flash-next-w4a16-fp8ple), the Albucino drafter, dfranzen’s packaging and SGLang wheels, and a Python build supplied by carsonrodrigues. The [manifest](agent/release.json) identifies these separately obtained dependencies. No weights, compiled GPU cache, Kaggle competition data or SDK are distributed here.

Lattice’s [asset inventory](agent/assets.json) lists all required files and their checksums. It references the [all-MiniLM-L6-v2 encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [PaddleOCR models distributed through RapidAI](https://github.com/RapidAI/RapidOCR/blob/main/python/MODEL_LICENSES.md) under Apache 2.0, and [ONNX Runtime](https://github.com/microsoft/onnxruntime) under MIT. The checkpoints and runtime files remain outside the repository.

## Games

The gallery includes the games linked below, including titles from [100 Games](https://github.com/NnopponS/100-games). Other practice environments came from the [GGA Practice Pack](https://www.kaggle.com/datasets/teddybrown414/gga-practice-pack) and [Open Jam collection](https://www.kaggle.com/datasets/alexchilton/gga-open-jam-games-test-set). The project records gameplay and replays agent inputs. The original creators retain their rights to each game. Game visuals are excluded from the project MIT license.

| Game and upstream source | Terms |
|---|---|
| [Pipe Connect](https://github.com/NnopponS/100-games/tree/56fccaa09b157859dfd688fa5bf1d06e2555a910/64-pipe-connect) | [MIT](licenses/study_pipes.txt) |
| [Memory Match](https://github.com/NnopponS/100-games/tree/56fccaa09b157859dfd688fa5bf1d06e2555a910/06-memory-match) | [MIT](licenses/study_pairs.txt) |
| [Maze Runner](https://github.com/NnopponS/100-games/tree/56fccaa09b157859dfd688fa5bf1d06e2555a910/25-maze-runner) | [MIT](licenses/study_maze.txt) |
| [2048 · points](https://github.com/gabrielecirulli/2048/tree/478b6ec346e3787f589e4af751378d06ded4cbbc) | [MIT](licenses/holdout_2048.txt) |
| [2048 · tile](https://github.com/NnopponS/100-games/tree/56fccaa09b157859dfd688fa5bf1d06e2555a910/09-2048) | [MIT](licenses/study_equal.txt) |
| [Lights Out](https://github.com/NnopponS/100-games/tree/56fccaa09b157859dfd688fa5bf1d06e2555a910/32-lights-out) | [MIT](licenses/study_lights.txt) |
| [Ski Slope](https://github.com/NnopponS/100-games/tree/56fccaa09b157859dfd688fa5bf1d06e2555a910/43-ski-slope) | [MIT](licenses/arcade_ski_slope.txt) |
| [Catch Falling](https://github.com/NnopponS/100-games/tree/56fccaa09b157859dfd688fa5bf1d06e2555a910/40-catch-falling) | [MIT](licenses/arcade_catch_falling.txt) |
| [Rhythm Tap](https://github.com/NnopponS/100-games/tree/56fccaa09b157859dfd688fa5bf1d06e2555a910/58-rhythm-tap) | [MIT](licenses/cue_rhythm.txt) |
| [Ghost Catch](https://github.com/NnopponS/100-games/tree/56fccaa09b157859dfd688fa5bf1d06e2555a910/94-ghost-catch) | [MIT](licenses/motion_ghost_catch.txt) |
| [Treasure Dive](https://github.com/NnopponS/100-games/tree/56fccaa09b157859dfd688fa5bf1d06e2555a910/92-treasure-dive) | [MIT](licenses/arcade_treasure_dive.txt) |
| [Neon Siege](https://github.com/AbdelazizAhmedMohamedAhmed/shooter-game/tree/b468a2ba761889957bd6a34540a644fba90ee177) | [MIT](licenses/drill_siege.txt) |
| [Basketball](https://github.com/NnopponS/100-games/tree/56fccaa09b157859dfd688fa5bf1d06e2555a910/47-basketball) | [MIT](licenses/arcade_basketball.txt) |
| [Simon Says](https://github.com/NnopponS/100-games/tree/56fccaa09b157859dfd688fa5bf1d06e2555a910/11-simon-says) | [MIT](licenses/cue_sequence.txt) |
| [Dance Arrows](https://github.com/NnopponS/100-games/tree/56fccaa09b157859dfd688fa5bf1d06e2555a910/59-dance-arrows) | [MIT](licenses/arcade_dance_arrows.txt) |
| [Fishing](https://github.com/NnopponS/100-games/tree/56fccaa09b157859dfd688fa5bf1d06e2555a910/44-fishing) | [MIT](licenses/arcade_fishing.txt) |
| [Zombie Survival](https://github.com/singhnandini60810-sys/Zombie/tree/8a17f7107bdfe0c4412e73a69fe4fe10a98ce785) | [MIT](licenses/drill_extra_survival.txt) |
| [Hextris](https://github.com/Hextris/hextris/tree/3f4847dc8fd7dab3d1c87e6324b9159d92fbd396) | [GPL-3.0](licenses/holdout_hextris.txt) |
| [Blast 13 Kilobytes](https://github.com/js13kGames/blast-13-kilobytes) | [MIT](licenses/blast_13kb.txt) |
| [Rainbow Dash](https://github.com/js13kGames/rainbow-dash) | [MIT](licenses/rainbow_dash.txt) |
| [Refuel the Factory](https://github.com/js13kGames/refuel-the-factory) | [MIT](licenses/refuel_factory.txt) |
| [A Lovely Day for a Drive](https://github.com/js13kGames/its-a-lovely-day-for-a-drive) | [MIT](licenses/lovely_drive.txt) |
| [TIR](https://github.com/js13kGames/tir) | [MIT](licenses/tir.txt) |
| [Protect the Base](https://github.com/js13kGames/protect-the-base) | [MIT](licenses/protect_the_base.txt) |
| [2048](https://github.com/gabrielecirulli/2048/tree/478b6ec346e3787f589e4af751378d06ded4cbbc) | [MIT](licenses/g2048.txt) |
| [Black Hole Square](https://github.com/Quinten/black-hole-square/tree/4a760a0f3d182c833e345937a0fe4b7704afd737) | [MIT](licenses/black_hole_square.txt) |
| [Canvas Cruiser](https://github.com/v-p-m/canvas-cruiser/tree/586daa15006f531abfbbb45ca2754bb1209a99f5) | [MIT](licenses/canvas_cruiser.txt) |
| [Canvas TD](https://github.com/tddyco/canvas-td/tree/3309b741e7bf86cacb7fd3c1938ac20442c3bbbc) | [MIT](licenses/canvas_td.txt) |
| [Elematter](https://github.com/jackrugile/elematter-js13k/tree/b7c4c0a9e06446a9afacbd605ea1efb0ae3433ae) | [MIT](licenses/elematter.txt) |
| [Klondike](https://github.com/milsaware/Javascript-Solitaire/tree/2fa74dad803d4d90841ca65089713c8351015a6b) | [GPL-3.0](licenses/klondike.txt) |
| [Progress Knight](https://github.com/ihtasham42/progress-knight/tree/f6dd0c3c444d838f80325bbdca918160b99e89e5) | [Unlicense](licenses/progress_knight.txt) |
| [PuttLab](https://github.com/MateusSKV9/puttlab/tree/35a86b8b183391ebd9a872f54dbae3863292525b) | [MIT](licenses/puttlab.txt) |
| [Radius Raid](https://github.com/jackrugile/radius-raid-js13k/tree/361ab5166570cfc8a29a4fc15c9afba566117b66) | [MIT](licenses/radius_raid.txt) |
| [ShapeBlocks](https://github.com/js13kGames/shapeblocks) | [MIT](licenses/shapeblocks.txt) |
| [Space Huggers](https://github.com/KilledByAPixel/SpaceHuggers/tree/c31a5aaa116842bed4b7385921eaef54dea9681d) | [GPL-3.0](licenses/space_huggers.txt) |
| [Zero Volt X](https://github.com/deepnight/ld39-zeroVoltX/tree/10ffc738f7d2da1e79e3d84b13f573ee4c7d49da) | [Apache-2.0](licenses/zero_volt_x.txt) |
