"""Descriptor hooks: what the host calls when the gate wakes.

A hook is a function hook(index, name, image). hil_run.py calls it once per
woken frame. The stub only counts the calls. The real heavy descriptor (SALAD)
is measured separately by salad_measure.py on the GPU machine, over the same
frames, and its energy per frame is passed to hil_run.py or energy_report.py.

To plug your own: python hil_run.py ... --hook mymodule:myfunction
"""
calls = []


def stub(index, name, image):
    """Stand-in for the heavy descriptor: records that it was woken, does no work."""
    calls.append(index)
