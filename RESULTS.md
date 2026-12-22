# Kaggle results

**Lattice · 0.400**  ·  2026-12-22 14:42 UTC+8  ·  Public rank **325 / 3,314**

[Agent and gameplay](README.md) · [Data](docs/data/results.json) · [Live leaderboard](https://www.kaggle.com/competitions/generalist-gaming-agent/leaderboard)

The public board tracks the team’s best score. A separate set of 16 games decides the final ranking.

![Public team score and rank over time](docs/figures/progress.png)

Points show archived leaderboard snapshots. Lines connect observations. Times are UTC+8.

## Personal bests

| Agent | Score | Change | First observed rank |
|---|---:|---|---:|
| Lattice | 0.400 | Read the grid from the screen, predict how a move changes it and check the next image. | 325 / 3,314 |
| Glimmer | 0.394 | Move the pointer to reveal faint targets before clicking. Exclude moving counters. | 426 / 3,250 |
| Shelter | 0.391 | Calibrate lane positions and check whether a moving threat is in range. | 476 / 3,198 |
| Kite | 0.386 | Add drag geometry, card moves and shape matching. | 419 / 2,682 |
| Sail | 0.376 | Pair a 125B model with four fast control routines. | 592 / 2,640 |
| Sky | 0.181 | Pair a 35B model with the existing controller. | 1,604 / 2,631 |
| Tempo | 0.049 | Adjust the timing of repeated and delayed inputs. | 2,333 / 2,613 |
| 35B-B | 0.036 | Adapt a 35B model on external trajectories for 16k steps. | 2,341 / 2,540 |

## All submissions

Bold entries set a new public best. Unscored runs are labeled. A single run cannot isolate the effect of a change.

| Submitted | Run | Score | Change | ID |
|---|---|---:|---|---:|
| 2026-12-22 08:01 | **Lattice** | 0.400 | Read the grid from the screen, predict how a move changes it and check the next image. | 60242106 |
| 2026-12-22 01:49 | Helix | 0.377 | Separate the firing direction from steering and recheck the screen after a loss. | 60231540 |
| 2026-12-21 14:21 | **Glimmer** | 0.394 | Move the pointer to reveal faint targets before clicking. Exclude moving counters. | 60203946 |
| 2026-12-21 10:21 | Leadmark | 0.375 | Predict where a clickable target will be when the input arrives. | 60195163 |
| 2026-12-21 08:00 | Rejoin | 0.364 | Recheck the end of a round and look for new targets after unloading. | 60188745 |
| 2026-12-20 22:55 | **Shelter** | 0.391 | Calibrate lane positions and check whether a moving threat is in range. | 60171480 |
| 2026-12-20 20:29 | Passage B | 0.372 | Recheck motion estimates, controls and running jumps during play. | 60166237 |
| 2026-12-20 16:36 | Inlet | 0.381 | Add screen-based restart checks, item capacity and keyboard flight controls. | 60157604 |
| 2026-12-20 10:35 | Reef Early | 0.376 | Rank possible directions with a model trained on short movement tasks. | 60143410 |
| 2026-12-20 08:39 | Harbor | 0.363 | Estimate relative motion before crossing or changing lanes. | 60139189 |
| 2026-12-19 20:54 | Dawn | 0.362 | Start moving sooner when the game is already active. | 60113928 |
| 2026-12-19 11:15 | Beacon | 0.351 | Check start prompts and when to hand control to the next turn. | 60090954 |
| 2026-12-19 07:44 | Trek | 0.372 | Separate starting play from steering, tapping and travel. | 60082521 |
| 2026-12-19 03:16 | Solace | 0.352 | Ask for a second reading when visual roles are uncertain. | 60075915 |
| 2026-12-18 21:54 | Cirrus | 0.385 | Track flying objects and group repeated shots into short bursts. | 60064755 |
| 2026-12-18 13:52 | Arcade | 0.345 | Read object roles, interface elements and the actions available on a turn. | 60045347 |
| 2026-12-18 07:00 | Canopy 3 | 0.352 | Coordinate movement, aiming and firing in a single input sequence. | 60030685 |
| 2026-12-16 05:55 | Horizon | 0.359 | Measure press duration from the screen and sustain movement during input gaps. | 59937703 |
| 2026-12-16 02:30 | Forge | 0.373 | Review live control programs in a separate request stream. | 59931681 |
| 2026-12-15 14:28 | Tern | 0.372 | Limit keyboard output to controls inferred from the brief. | 59905629 |
| 2026-12-15 08:00 | Breeze | 0.350 | Ask the planner to review recent inputs against visible progress. | 59892247 |
| 2026-12-15 08:00 | Swift | 0.384 | Reduce direct vision input to 512 px and shorten waits. | 59892217 |
| 2026-12-14 22:08 | **Kite** | 0.386 | Add drag geometry, card moves and shape matching. | 59871243 |
| 2026-12-14 17:33 | Compass | 0.320 | Distinguish digit keys from action durations. | 59859225 |
| 2026-12-14 15:56 | Reference | 0.345 | Reproduce the public v22 decision policy. | 59854855 |
| 2026-12-14 11:17 | **Sail** | 0.376 | Pair a 125B model with four fast control routines. | 59842701 |
| 2026-12-14 09:49 | **Sky** | 0.181 | Pair a 35B model with the existing controller. | 59839724 |
| 2026-12-14 05:03 | **Tempo** | 0.049 | Adjust the timing of repeated and delayed inputs. | 59828410 |
| 2026-12-14 03:48 | Layout | 0.026 | Use screen layout to locate interactive regions. | 59826300 |
| 2026-12-13 23:13 | Broad | Error | Combine several control routines under one policy. | 59815294 |
| 2026-12-13 22:53 | 4B | 0.026 | Use a 4B vision model for direct control on CPU. | 59814387 |
| 2026-12-07 20:07 | 61M-C | 0.025 | Extend training to 24.58M sampled examples in the cloud. | 59492107 |
| 2026-12-07 20:03 | 61M-L | 0.027 | Train the local 61M policy on 12.29M sampled examples. | 59491942 |
| 2026-12-07 19:41 | 35B-Base | No score | Disable the adapter for a base model check. | 59491186 |
| 2026-12-07 12:29 | **35B-B** | 0.036 | Adapt a 35B model on external trajectories for 16k steps. | 59474565 |

## Rank history

Ranks belong to the team at the time of each snapshot. A score can stay fixed while its rank changes.

| Observed | Score | Rank | Teams |
|---|---:|---:|---:|
| 2026-12-22 14:42 | 0.400 | 325 | 3,314 |
| 2026-12-22 08:46 | 0.394 | 436 | 3,285 |
| 2026-12-22 06:56 | 0.394 | 435 | 3,282 |
| 2026-12-22 04:16 | 0.394 | 434 | 3,274 |
| 2026-12-22 01:51 | 0.394 | 433 | 3,267 |
| 2026-12-21 23:24 | 0.394 | 432 | 3,259 |
| 2026-12-21 20:31 | 0.394 | 426 | 3,250 |
| 2026-12-21 18:22 | 0.391 | 487 | 3,240 |
| 2026-12-21 14:24 | 0.391 | 485 | 3,230 |
| 2026-12-21 12:16 | 0.391 | 483 | 3,221 |
| 2026-12-21 11:00 | 0.391 | 483 | 3,216 |
| 2026-12-21 10:01 | 0.391 | 482 | 3,214 |
| 2026-12-21 09:00 | 0.391 | 482 | 3,209 |
| 2026-12-21 08:00 | 0.391 | 482 | 3,207 |
| 2026-12-21 07:01 | 0.391 | 480 | 3,204 |
| 2026-12-21 04:59 | 0.391 | 476 | 3,198 |
| 2026-12-21 04:24 | 0.386 | 594 | 3,195 |
| 2026-12-21 03:42 | 0.386 | 591 | 3,195 |
| 2026-12-20 22:58 | 0.386 | 588 | 3,175 |
| 2026-12-20 21:49 | 0.386 | 586 | 3,172 |
| 2026-12-20 20:01 | 0.386 | 585 | 3,170 |
| 2026-12-20 17:11 | 0.386 | 584 | 3,162 |
| 2026-12-20 14:34 | 0.386 | 581 | 3,155 |
| 2026-12-20 08:51 | 0.386 | 577 | 3,136 |
| 2026-12-20 01:03 | 0.386 | 566 | 3,118 |
| 2026-12-20 00:35 | 0.386 | 566 | 3,116 |
| 2026-12-19 23:47 | 0.386 | 566 | 3,113 |
| 2026-12-19 23:12 | 0.386 | 566 | 3,111 |
| 2026-12-19 22:43 | 0.386 | 566 | 3,110 |
| 2026-12-19 22:17 | 0.386 | 566 | 3,110 |
| 2026-12-19 21:54 | 0.386 | 565 | 3,108 |
| 2026-12-19 21:25 | 0.386 | 565 | 3,108 |
| 2026-12-19 20:54 | 0.386 | 563 | 3,108 |
| 2026-12-19 20:30 | 0.386 | 562 | 3,105 |
| 2026-12-19 18:27 | 0.386 | 560 | 3,097 |
| 2026-12-19 17:45 | 0.386 | 560 | 3,096 |
| 2026-12-19 17:15 | 0.386 | 558 | 3,096 |
| 2026-12-19 16:18 | 0.386 | 557 | 3,095 |
| 2026-12-19 13:49 | 0.386 | 553 | 3,091 |
| 2026-12-19 13:29 | 0.386 | 553 | 3,090 |
| 2026-12-19 12:20 | 0.386 | 552 | 3,087 |
| 2026-12-19 11:10 | 0.386 | 552 | 3,087 |
| 2026-12-19 10:14 | 0.386 | 552 | 3,084 |
| 2026-12-19 09:04 | 0.386 | 552 | 3,078 |
| 2026-12-19 08:06 | 0.386 | 552 | 3,076 |
| 2026-12-19 07:24 | 0.386 | 552 | 3,073 |
| 2026-12-19 06:43 | 0.386 | 551 | 3,070 |
| 2026-12-19 05:11 | 0.386 | 549 | 3,066 |
| 2026-12-19 04:14 | 0.386 | 545 | 3,060 |
| 2026-12-19 03:42 | 0.386 | 544 | 3,056 |
| 2026-12-19 02:10 | 0.386 | 543 | 3,053 |
| 2026-12-18 20:28 | 0.386 | 537 | 3,026 |
| 2026-12-18 12:50 | 0.386 | 525 | 3,008 |
| 2026-12-18 12:26 | 0.386 | 524 | 3,007 |
| 2026-12-18 11:56 | 0.386 | 524 | 3,004 |
| 2026-12-18 10:58 | 0.386 | 524 | 2,995 |
| 2026-12-18 10:02 | 0.386 | 522 | 2,992 |
| 2026-12-18 09:01 | 0.386 | 522 | 2,988 |
| 2026-12-18 08:01 | 0.386 | 518 | 2,986 |
| 2026-12-18 07:18 | 0.386 | 516 | 2,981 |
| 2026-12-18 06:26 | 0.386 | 514 | 2,977 |
| 2026-12-18 04:29 | 0.386 | 513 | 2,968 |
| 2026-12-18 03:02 | 0.386 | 510 | 2,962 |
| 2026-12-18 00:51 | 0.386 | 508 | 2,947 |
| 2026-12-17 23:24 | 0.386 | 508 | 2,945 |
| 2026-12-17 21:27 | 0.386 | 507 | 2,943 |
| 2026-12-17 19:48 | 0.386 | 505 | 2,936 |
| 2026-12-17 18:48 | 0.386 | 504 | 2,930 |
| 2026-12-17 15:16 | 0.386 | 500 | 2,917 |
| 2026-12-17 13:25 | 0.386 | 499 | 2,909 |
| 2026-12-17 09:38 | 0.386 | 493 | 2,887 |
| 2026-12-17 08:00 | 0.386 | 488 | 2,882 |
| 2026-12-17 01:57 | 0.386 | 477 | 2,853 |
| 2026-12-17 00:39 | 0.386 | 476 | 2,847 |
| 2026-12-16 22:19 | 0.386 | 475 | 2,835 |
| 2026-12-16 14:50 | 0.386 | 465 | 2,811 |
| 2026-12-16 12:12 | 0.386 | 464 | 2,802 |
| 2026-12-16 08:37 | 0.386 | 462 | 2,792 |
| 2026-12-16 07:39 | 0.386 | 462 | 2,789 |
| 2026-12-16 05:39 | 0.386 | 462 | 2,777 |
| 2026-12-16 02:46 | 0.386 | 453 | 2,766 |
| 2026-12-15 22:26 | 0.386 | 449 | 2,755 |
| 2026-12-15 21:49 | 0.386 | 446 | 2,754 |
| 2026-12-15 20:36 | 0.386 | 444 | 2,748 |
| 2026-12-15 14:25 | 0.386 | 434 | 2,717 |
| 2026-12-15 09:26 | 0.386 | 426 | 2,702 |
| 2026-12-15 04:27 | 0.386 | 419 | 2,682 |
| 2026-12-14 17:33 | 0.376 | 592 | 2,640 |
| 2026-12-14 15:56 | 0.181 | 1,604 | 2,631 |
| 2026-12-14 13:44 | 0.049 | 2,345 | 2,624 |
| 2026-12-14 13:15 | 0.049 | 2,342 | 2,621 |
| 2026-12-14 12:29 | 0.049 | 2,339 | 2,620 |
| 2026-12-14 10:59 | 0.049 | 2,333 | 2,613 |
| 2026-12-14 10:42 | 0.036 | 2,396 | 2,610 |
| 2026-12-14 09:51 | 0.036 | 2,393 | 2,605 |
| 2026-12-14 09:12 | 0.036 | 2,391 | 2,604 |
| 2026-12-14 08:40 | 0.036 | 2,388 | 2,601 |
| 2026-12-14 07:29 | 0.036 | 2,383 | 2,597 |
| 2026-12-14 06:27 | 0.036 | 2,377 | 2,590 |
| 2026-12-14 05:48 | 0.036 | 2,376 | 2,588 |
| 2026-12-14 04:59 | 0.036 | 2,371 | 2,582 |
| 2026-12-14 04:14 | 0.036 | 2,370 | 2,580 |
| 2026-12-14 03:08 | 0.036 | 2,367 | 2,574 |
| 2026-12-14 01:35 | 0.036 | 2,363 | 2,566 |
| 2026-12-13 18:50 | 0.036 | 2,341 | 2,540 |
