Time per frame against the number of stored keyframes. CPU: Intel(R) Xeon(R) Processor @ 2.30GHz, 4 cores. Random images, 100 frames timed one at a time.
SAD and HOG: resize, descriptor and match against all keyframes. Akida gate: one forward pass on the SOFTWARE backend
(a CPU simulation, not the chip), output layer of N neurons, untrained weights. Not a measurement of the board.
The software backend's time can depend on how many neurons are active; trained gates took 2.1 to 2.8 ms per frame in the dry runs.

| Stored keyframes | SAD, ms per frame (median / p95) | HOG, ms per frame (median / p95) | Akida gate on the software backend, ms per frame (median / p95) | Gate parameters | Gate on the AKD1000 device model (MapMode.Minimal) |
|---|---|---|---|---|---|
| 100 | 0.56 / 0.64 | 0.43 / 0.49 | 1.77 / 1.81 | 26052 | 4 of 78 processors |
| 1000 | 3.84 / 4.40 | 0.79 / 0.86 | 1.81 / 2.04 | 142152 | 4 of 78 processors |
| 10000 | 53.85 / 71.24 | 4.15 / 4.41 | 1.85 / 2.88 | 1303152 | 4 of 78 processors |
