Wake-up gate for place recognition on Akida AKD1000

Setup (Python 3.11):
  pip install akida cnn2snn quantizeml akida-models scikit-learn pillow matplotlib

Data: GardensPoint Walking, three folders with Image000.jpg ... Image199.jpg:
  day_left/  day_right/  night_right/

Run (about 10 minutes on a laptop CPU, no GPU needed):
  python gate.py <GardensPointWalking dir> out
  -> out/results.json, out/curves.json, out/gate_A.fbz, out/gate_B.fbz

On the machine with the board:
  python on_chip.py out/gate_A.fbz <GardensPointWalking dir>
  -> frames per second, energy per frame, floor power, agreement with the software backend

Files here:
  results.json        numbers behind Table 1 (software backend)
  gate_A.fbz, gate_B.fbz   converted Akida models from that run
  fig_gate_curve.png  revisits caught against false wakes, day-right query
  fit_check.py        processors each network needs on the AKD1000 (python fit_check.py gate_A.fbz)
