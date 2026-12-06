## Split A: rooms left out of the map: ST-A, TL-A

119 keyframes from seq1_cloudy1: 2PO1-A 16, CR-A 84, PA-A 19.

| Setting | Training images | Images per run |
|---|---|---|
| 1 | 119 | cloudy1 119 |
| all | 772 | cloudy1 119, cloudy2 88, night1 112, night2 112, sunny1 111, sunny2 115, sunny3 115 |
| all_notmap | 1129 | cloudy1 119, cloudy2 88, night1 112, night2 112, sunny1 111, sunny2 115, sunny3 115, seq3_cloudy1 119, seq3_sunny1 119, saarbruecken_night1 119 |

Held-out runs of the standard path (every 2 frames; known: keyframe within 0.5 m and 30 degrees; new: no keyframe within 1.5 m):

| Held-out run | Query frames | Known | New | Excluded: band | Excluded: heading | Rooms of the new frames |
|---|---|---|---|---|---|---|
| seq1_cloudy3 | 836 | 607 | 135 | 47 | 47 | ST-A 25, TL-A 110 |
| seq1_night3 | 852 | 583 | 138 | 90 | 41 | ST-A 34, TL-A 104 |
| seq1_sunny4 | 889 | 642 | 140 | 31 | 76 | ST-A 36, TL-A 104 |

Runs of the extended path (another trajectory through the same rooms, plus rooms the map run never enters). Known = on route + off route.

| Extended run | Query frames | Known, on route | Known, off route | Excluded: far (mapped room, more than 1.5 m from every keyframe) | New, rooms left out | New, other rooms | Excluded: band | Rooms of the new frames |
|---|---|---|---|---|---|---|---|---|
| seq2_cloudy1 | 1073 | 667 | 57 (19 at a keyframe position with another heading, 38 more than 0.5 m from every keyframe) | 0 | 115 | 191 | 43 | 1PO-A 69, 2PO2-A 52, LO-A 70, ST-A 26, TL-A 89 |
| seq2_sunny1 | 1160 | 541 | 98 (26 at a keyframe position with another heading, 72 more than 0.5 m from every keyframe) | 0 | 155 | 323 | 43 | 1PO-A 78, 2PO2-A 54, KT-A 108, LO-A 83, ST-A 46, TL-A 109 |

Leakage test, split A (per query run):

- the run is no training run and gives no image of the class 'not in the map': cloudy3 PASS, night3 PASS, sunny4 PASS, extended cloudy1 PASS, extended sunny1 PASS
- no image file is shared with the training images (class 'not in the map' included): cloudy3 PASS, night3 PASS, sunny4 PASS, extended cloudy1 PASS, extended sunny1 PASS
- no image is byte-identical to a training image: cloudy3 PASS, night3 PASS, sunny4 PASS, extended cloudy1 PASS, extended sunny1 PASS
- the run does not overlap any training run in time: cloudy3 PASS, night3 PASS, sunny4 PASS, extended cloudy1 PASS, extended sunny1 PASS
- every new frame is at least 1 m from every training image of the map: cloudy3 PASS, night3 PASS, sunny4 PASS, extended cloudy1 PASS, extended sunny1 PASS
- no training image of the map is from a room left out: cloudy3 PASS, night3 PASS, sunny4 PASS, extended cloudy1 PASS, extended sunny1 PASS
- the images of the class 'not in the map' come from no run of the mapped part of the building: cloudy3 PASS, night3 PASS, sunny4 PASS, extended cloudy1 PASS, extended sunny1 PASS
- it has known and new frames: cloudy3 PASS, night3 PASS, sunny4 PASS, extended cloudy1 PASS, extended sunny1 PASS
- closest training image of the map to a new frame: cloudy3 1.48 m, night3 1.50 m, sunny4 1.51 m, extended cloudy1 1.40 m, extended sunny1 1.09 m

## Split B: rooms left out of the map: PA-A, 2PO1-A

117 keyframes from seq1_cloudy1: CR-A 84, ST-A 12, TL-A 21.

| Setting | Training images | Images per run |
|---|---|---|
| 1 | 117 | cloudy1 117 |
| all | 779 | cloudy1 117, cloudy2 109, night1 113, night2 107, sunny1 113, sunny2 110, sunny3 110 |
| all_notmap | 1130 | cloudy1 117, cloudy2 109, night1 113, night2 107, sunny1 113, sunny2 110, sunny3 110, seq3_cloudy1 117, seq3_sunny1 117, saarbruecken_night1 117 |

Held-out runs of the standard path (every 2 frames; known: keyframe within 0.5 m and 30 degrees; new: no keyframe within 1.5 m):

| Held-out run | Query frames | Known | New | Excluded: band | Excluded: heading | Rooms of the new frames |
|---|---|---|---|---|---|---|
| seq1_cloudy3 | 836 | 609 | 146 | 72 | 9 | 2PO1-A 79, PA-A 67 |
| seq1_night3 | 852 | 599 | 155 | 73 | 25 | 2PO1-A 80, PA-A 75 |
| seq1_sunny4 | 889 | 592 | 183 | 90 | 24 | 2PO1-A 76, PA-A 107 |

Runs of the extended path (another trajectory through the same rooms, plus rooms the map run never enters). Known = on route + off route.

| Extended run | Query frames | Known, on route | Known, off route | Excluded: far (mapped room, more than 1.5 m from every keyframe) | New, rooms left out | New, other rooms | Excluded: band | Rooms of the new frames |
|---|---|---|---|---|---|---|---|---|
| seq2_cloudy1 | 1073 | 627 | 57 (21 at a keyframe position with another heading, 36 more than 0.5 m from every keyframe) | 0 | 108 | 191 | 90 | 1PO-A 69, 2PO1-A 54, 2PO2-A 52, LO-A 70, PA-A 54 |
| seq2_sunny1 | 1160 | 571 | 105 (36 at a keyframe position with another heading, 69 more than 0.5 m from every keyframe) | 0 | 106 | 323 | 55 | 1PO-A 78, 2PO1-A 51, 2PO2-A 55, KT-A 107, LO-A 83, PA-A 55 |

Leakage test, split B (per query run):

- the run is no training run and gives no image of the class 'not in the map': cloudy3 PASS, night3 PASS, sunny4 PASS, extended cloudy1 PASS, extended sunny1 PASS
- no image file is shared with the training images (class 'not in the map' included): cloudy3 PASS, night3 PASS, sunny4 PASS, extended cloudy1 PASS, extended sunny1 PASS
- no image is byte-identical to a training image: cloudy3 PASS, night3 PASS, sunny4 PASS, extended cloudy1 PASS, extended sunny1 PASS
- the run does not overlap any training run in time: cloudy3 PASS, night3 PASS, sunny4 PASS, extended cloudy1 PASS, extended sunny1 PASS
- every new frame is at least 1 m from every training image of the map: cloudy3 PASS, night3 PASS, sunny4 PASS, extended cloudy1 PASS, extended sunny1 PASS
- no training image of the map is from a room left out: cloudy3 PASS, night3 PASS, sunny4 PASS, extended cloudy1 PASS, extended sunny1 PASS
- the images of the class 'not in the map' come from no run of the mapped part of the building: cloudy3 PASS, night3 PASS, sunny4 PASS, extended cloudy1 PASS, extended sunny1 PASS
- it has known and new frames: cloudy3 PASS, night3 PASS, sunny4 PASS, extended cloudy1 PASS, extended sunny1 PASS
- closest training image of the map to a new frame: cloudy3 1.44 m, night3 1.46 m, sunny4 1.48 m, extended cloudy1 1.40 m, extended sunny1 1.12 m

Class 'not in the map': seq3_cloudy1, seq3_sunny1, saarbruecken_seq1_night1, as many images per run as the split has keyframes, evenly spaced over the run.

LEAKAGE TEST: PASS

Sheets: runs/label_check/cold2_*.png
