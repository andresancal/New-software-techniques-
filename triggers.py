"""When should the host ask for a loop closure? Pluggable relocalization triggers, and the wake decision.

A trigger has three members:
  update(step_m, frames=1)   called once per frame with the distance travelled since the last frame
  active                     True when a loop closure is wanted
  reset()                    called when the descriptor has run for a loop closure

To use a pose-uncertainty estimate later, write a class with these three members and return it
from make_trigger().

The two reasons to wake the heavy descriptor:
  "new_or_changed"  the gate fires: the 5-frame mean score is at or below the threshold
  "relocalize"      the trigger is active and the gate says "known" (score above the threshold),
                    which is where a loop closure can succeed
"""


class DistanceTrigger:
    """Active once the robot has travelled distance_m since the last correction."""

    def __init__(self, distance_m):
        self.distance_m, self.travelled = float(distance_m), 0.0

    def update(self, step_m, frames=1):
        self.travelled += float(step_m)

    @property
    def active(self):
        return self.travelled >= self.distance_m

    def reset(self):
        self.travelled = 0.0


class FrameTrigger:
    """Active once a number of frames has passed since the last correction (a timer)."""

    def __init__(self, frames):
        self.frames, self.count = int(frames), 0

    def update(self, step_m, frames=1):
        self.count += frames

    @property
    def active(self):
        return self.count >= self.frames

    def reset(self):
        self.count = 0


class NoTrigger:
    active = False

    def update(self, step_m, frames=1):
        pass

    def reset(self):
        pass


def make_trigger(cfg, have_distance):
    r = cfg["relocalize"]
    kind = r["trigger"]
    if kind == "distance" and not have_distance:
        kind = "frames"                      # no odometry for this sequence: fall back to the timer
    if kind == "distance":
        return DistanceTrigger(r["distance_m"])
    if kind == "frames":
        return FrameTrigger(r["frames"])
    return NoTrigger()


def decide(mean_score, threshold, trigger, step_m=0.0):
    """One frame of the host's logic. Returns the wake reason, or None when nothing runs."""
    trigger.update(step_m)
    if mean_score <= threshold:
        return "new_or_changed"
    if trigger.active:
        trigger.reset()
        return "relocalize"
    return None


def replay(mean_scores, threshold, trigger, steps_m=None):
    """The decision for every frame of a recorded stream."""
    return [decide(m, threshold, trigger, 0.0 if steps_m is None else steps_m[i]) for i, m in enumerate(mean_scores)]
