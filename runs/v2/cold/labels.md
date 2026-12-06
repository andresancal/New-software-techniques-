Training images per setting (a keyframe gets a view from a run if that run passed within 0.5 m and 30 degrees of it):

| Views setting | Runs | Keyframes | Training images | Keyframes with a view, per run |
|---|---|---|---|---|
| 1 | seq1_cloudy1 | 119 | 119 | seq1_cloudy1 119 |
| 2 | seq1_cloudy1, seq1_night1 | 119 | 231 | seq1_cloudy1 119, seq1_night1 112 |
| all | seq1_cloudy1, seq1_cloudy2, seq1_cloudy3, seq1_night1, seq1_night2, seq1_night3 | 119 | 657 | seq1_cloudy1 119, seq1_cloudy2 88, seq1_cloudy3 109, seq1_night1 112, seq1_night2 112, seq1_night3 117 |

Keyframes per room: 2PO1-A 16, CR-A 84, PA-A 19. Not in the map: ST-A, TL-A.

Held-out runs (query), every 2 frames:

| Held-out run | Query frames | Known | New | Excluded: band | Excluded: heading | Rooms of the new frames | Median distance, known frame to its keyframe |
|---|---|---|---|---|---|---|---|
| seq1_sunny1 | 799 | 562 | 157 | 62 | 18 | ST-A 38, TL-A 119 | 0.16 m |
| seq1_sunny2 | 757 | 577 | 122 | 51 | 7 | ST-A 28, TL-A 94 | 0.14 m |
| seq1_sunny3 | 776 | 549 | 136 | 46 | 45 | ST-A 27, TL-A 109 | 0.14 m |
| seq1_sunny4 | 889 | 642 | 140 | 31 | 76 | ST-A 36, TL-A 104 | 0.19 m |

Leakage test (per held-out run):

- the run is in no training setting: sunny1 PASS, sunny2 PASS, sunny3 PASS, sunny4 PASS
- no image file is shared with the training images: sunny1 PASS, sunny2 PASS, sunny3 PASS, sunny4 PASS
- no image is byte-identical to a training image: sunny1 PASS, sunny2 PASS, sunny3 PASS, sunny4 PASS
- the run does not overlap any training run in time: sunny1 PASS, sunny2 PASS, sunny3 PASS, sunny4 PASS
- every new frame is at least 1 m from every training image: sunny1 PASS, sunny2 PASS, sunny3 PASS, sunny4 PASS
- no training image is from a room outside the map: sunny1 PASS, sunny2 PASS, sunny3 PASS, sunny4 PASS
- it has known and new frames: sunny1 PASS, sunny2 PASS, sunny3 PASS, sunny4 PASS
- closest training image to a new frame: sunny1 1.49 m, sunny2 1.49 m, sunny3 1.49 m, sunny4 1.51 m

LEAKAGE TEST: PASS

Contact sheets: runs/label_check/cold_views.png and cold_<held-out run>.png
