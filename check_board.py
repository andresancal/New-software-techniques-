"""Is the AKD1000 visible, and can its power meter be read? Run this first when the board is connected.

Usage: python check_board.py
Expected with the board: one device listed with its version (BC.00.000.002 for the AKD1000),
"power meter: available", and a floor power in mW. Without the board: "No Akida device found." and exit code 1.
"""
import sys
import akida

print("akida", akida.__version__)
try:
    devices = akida.devices()
except Exception as e:
    print(f"akida.devices() failed: {e}")
    sys.exit(1)
if not devices:
    print("No Akida device found. Board runs (run_board_all.sh, hil_run.py --backend board) stop here.")
    print("Check: the board is seated or plugged in, the akida-pcie driver is loaded (lsmod | grep akida),")
    print("and /dev/akida* exists and is readable by your user.")
    sys.exit(1)
for i, d in enumerate(devices):
    print(f"device {i}: version {d.version}, ip {d.ip_version}, {len(d.mesh.nps)} neural processors")
    if d.soc is None:
        print("  power meter: not available on this device (no SoC driver), energy cannot be read")
        continue
    try:
        d.soc.power_measurement_enabled = True
        print("  power meter: available, floor power", d.soc.power_meter.floor, "mW")
    except Exception as e:
        print(f"  power meter: could not be read ({e}), energy cannot be measured")
