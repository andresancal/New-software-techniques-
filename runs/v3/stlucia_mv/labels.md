St Lucia, traverses 08:45, 10:00, 12:10, 14:10 of 10 September 2009. Route: 0-3200 m of the 08:45 traverse, in segments of 200 m (counted from 0).
Known: a keyframe within 10 m and 30 degrees. New: no keyframe within 25 m.

## Split A

Segments not in the map (removed from every traverse): [2, 7, 12]. Segments held out per traverse (removed from that traverse only): 08:45: [0, 5, 10, 15]; 10:00: [1, 6, 11]; 12:10: [3, 8, 13]; 14:10: [4, 9, 14].
Keyframes: 437. Training images: 1311 (08:45 306, 10:00 335, 12:10 335, 14:10 335). Views per keyframe: 3 views: 437 keyframes.

| Query traverse | Query frames | Known (held out) | New (not in the map) | Excluded: edge | Excluded: band | Pieces of the drive | Median distance, known frame to its keyframe |
|---|---|---|---|---|---|---|---|
| 08:45 | 1041 | 601 | 312 | 21 | 107 | 7 | 1.9 m |
| 10:00 | 739 | 267 | 367 | 9 | 96 | 3 | 2.5 m |
| 12:10 | 650 | 318 | 236 | 12 | 84 | 3 | 2.9 m |
| 14:10 | 661 | 255 | 294 | 17 | 95 | 6 | 2.3 m |

Leakage test (per query traverse):

- no query image is a training image: 08:45 PASS, 10:00 PASS, 12:10 PASS, 14:10 PASS
- no query image is byte-identical to a training image: 08:45 PASS, 10:00 PASS, 12:10 PASS, 14:10 PASS
- every known frame is at least 10 m from every training image of its own traverse: 08:45 PASS, 10:00 PASS, 12:10 PASS, 14:10 PASS
- every new frame is at least 15 m from every training image of any traverse: 08:45 PASS, 10:00 PASS, 12:10 PASS, 14:10 PASS
- every known frame is in a segment held out for its traverse: 08:45 PASS, 10:00 PASS, 12:10 PASS, 14:10 PASS
- every new frame is in a segment not in the map: 08:45 PASS, 10:00 PASS, 12:10 PASS, 14:10 PASS
- no keyframe is in a segment not in the map: 08:45 PASS, 10:00 PASS, 12:10 PASS, 14:10 PASS
- it has known and new frames: 08:45 PASS, 10:00 PASS, 12:10 PASS, 14:10 PASS
- closest own training image to a known frame, m: 08:45 10.3, 10:00 10.4, 12:10 10.1, 14:10 10.0
- closest training image to a new frame, m: 08:45 25.2, 10:00 24.8, 12:10 25.0, 14:10 24.6

## Split B

Segments not in the map (removed from every traverse): [4, 9, 14]. Segments held out per traverse (removed from that traverse only): 08:45: [2, 7, 12]; 10:00: [3, 8, 13]; 12:10: [0, 5, 10, 15]; 14:10: [1, 6, 11].
Keyframes: 436. Training images: 1308 (08:45 335, 10:00 334, 12:10 305, 14:10 334). Views per keyframe: 3 views: 436 keyframes.

| Query traverse | Query frames | Known (held out) | New (not in the map) | Excluded: edge | Excluded: band | Pieces of the drive | Median distance, known frame to its keyframe |
|---|---|---|---|---|---|---|---|
| 08:45 | 720 | 379 | 240 | 40 | 61 | 6 | 1.4 m |
| 10:00 | 642 | 340 | 226 | 8 | 68 | 3 | 2.4 m |
| 12:10 | 770 | 489 | 209 | 13 | 59 | 4 | 2.4 m |
| 14:10 | 553 | 263 | 217 | 18 | 55 | 6 | 2.3 m |

Leakage test (per query traverse):

- no query image is a training image: 08:45 PASS, 10:00 PASS, 12:10 PASS, 14:10 PASS
- no query image is byte-identical to a training image: 08:45 PASS, 10:00 PASS, 12:10 PASS, 14:10 PASS
- every known frame is at least 10 m from every training image of its own traverse: 08:45 PASS, 10:00 PASS, 12:10 PASS, 14:10 PASS
- every new frame is at least 15 m from every training image of any traverse: 08:45 PASS, 10:00 PASS, 12:10 PASS, 14:10 PASS
- every known frame is in a segment held out for its traverse: 08:45 PASS, 10:00 PASS, 12:10 PASS, 14:10 PASS
- every new frame is in a segment not in the map: 08:45 PASS, 10:00 PASS, 12:10 PASS, 14:10 PASS
- no keyframe is in a segment not in the map: 08:45 PASS, 10:00 PASS, 12:10 PASS, 14:10 PASS
- it has known and new frames: 08:45 PASS, 10:00 PASS, 12:10 PASS, 14:10 PASS
- closest own training image to a known frame, m: 08:45 10.0, 10:00 11.0, 12:10 10.3, 14:10 10.0
- closest training image to a new frame, m: 08:45 25.2, 10:00 25.5, 12:10 25.0, 14:10 25.5

LEAKAGE TEST: PASS

Contact sheets: runs/label_check/stlucia_mv_map_<split>.png, stlucia_mv_<split>_views.png, stlucia_mv_<split>_<traverse>.png
