"""D6's VLA agent (#126): the model alone in the control loop. Every decision step it gets the downward camera's
frame(s), the instruction, its height, position from the start and speed, and its last actions (the same question as
the expert's demonstrations, data/d6expert.py), and names one word; the drone flies that word for one step
(control/actions.py). The simulator is paused while the model answers, as for the D5 agents. An answer that is not a
word counts as invalid and the drone stops for that step.
"""

from skyground_vla.control import actions


def question(episode: dict, frames: dict, drone: dict, history: list[str]) -> dict:
    """What the model is asked at one step, as in the expert's demonstrations (data/d6expert.py)."""
    from skyground_vla.data import d6expert

    return {
        "sensors": frames,
        "expr": episode["instruction"],
        "history": history[-d6expert.HISTORY :],
        "pose": d6expert.pose({"drone": drone}, tuple(episode["start"])),
    }


def fly(client, episode: dict, decide, frames, time_limit: float, log=None, trace=None) -> dict:
    """Fly one episode already set up in the simulator. decide(sample) -> {"word" (None if unparsed), "raw",
    "seconds"} for a sample {"sensors", "expr", "history", "pose"}; frames() -> {"rgb", "tir", ...} the downward
    camera now; log(event) gets every decision, trace(t, frames, word) every step. Returns the episode's record, as
    the D5 agents do."""
    from skyground_vla.agents import expert
    from skyground_vla.scenarios import airsim_nh as nh
    from skyground_vla.sim import airsim as sim

    ground_z = episode["target"]["z"]
    t0 = sim.pose(client)["t"]
    history, command = [], (0.0, 0.0, 0.0)
    rec = {"finished": False, "model_calls": 0, "operator_asks": 0, "invalid": 0, "model_s": [], "words": {}}

    def on_tick(now):
        nh.move_target(client, episode, now - t0)

    while (t := sim.pose(client)["t"] - t0) < time_limit:
        nh.move_target(client, episode, t)
        client.simPause(True)  # the model answers about this moment
        f = frames()
        drone = expert.state(client, ground_z)
        d = decide(question(episode, f, drone, history))
        client.simPause(False)
        rec["model_calls"] += 1
        rec["model_s"].append(d["seconds"])
        word = d["word"]
        if word is None:
            rec["invalid"] += 1
            word = "stop"
        rec["words"][word] = rec["words"].get(word, 0) + 1
        history.append(word)
        if log:
            log({"t": round(t, 2), "event": "act", "raw": d["raw"], "word": word})
        if trace:
            trace(t, f, word)
        if word == "finished":
            rec["finished"] = True
            client.hoverAsync().join()
            break
        command = actions.execute(client, actions.setpoint(word, drone["height"]), command, on_tick)
    rec["seconds"] = round(sim.pose(client)["t"] - t0, 2)
    return rec


def flight(client, episode: dict, decide, trace=None) -> dict:
    """Fly one episode already set up in the simulator with decide (as in fly) and score it by the suite's rule
    (#109): the episode's record with "success", "collided", "distance_m" and every decision in "events". Low-light
    episodes darken the RGB frame as the drone sees it, seeded by the step."""
    import math

    from skyground_vla.scenarios import airsim_nh as nh
    from skyground_vla.sim import airsim as sim

    counter = [0]

    def frames():
        f = sim.frames(client, ("rgb", "tir"))
        if episode["light"] == "low":
            counter[0] += 1
            f["rgb"] = nh.low_light(f["rgb"], seed=counter[0])
        return f

    events = []
    stamp = client.simGetCollisionInfo().time_stamp
    rec = fly(client, episode, decide, frames, nh.TIME_LIMIT_S, events.append, trace)
    col = client.simGetCollisionInfo()
    collided = bool(col.has_collided and col.time_stamp > stamp)
    pos = client.getMultirotorState().kinematics_estimated.position
    tp = client.simGetObjectPose(nh.target_name(client, episode)).position
    drone, target = (pos.x_val, pos.y_val, pos.z_val), (tp.x_val, tp.y_val, tp.z_val)
    ok = nh.success(drone, target, rec["finished"], collided, rec["seconds"])
    return rec | {
        "success": ok,
        "collided": collided,
        "distance_m": round(math.dist(drone, target), 2),
        "events": events,
    }
