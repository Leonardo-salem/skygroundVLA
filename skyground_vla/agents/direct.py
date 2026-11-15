"""D5's reference (#113): an untuned VLM as the only decision maker, as DroneCATS's baseline. Each step it sees the
downward camera's frame, the instruction and its last HISTORY actions, and answers one action as JSON; the drone
executes it as a fixed step, then the model is asked again. The simulator is paused while the model answers, as
for the modular agent.
"""

import json
import math
import re

ACTIONS = ("forward", "back", "left", "right", "up", "down", "yaw_left", "yaw_right", "finished")
STEP_M = 3.0
STEP_DEG = 30.0
SPEED = 3.0  # m/s for a step
HISTORY = 5

PROMPT = (
    "You control a drone flying above a neighbourhood. Its camera looks straight down; the top of the image is the "
    "drone's front.\nInstruction: {instruction}\nYour last actions: {history}.\n"
    "Choose the next action, one of: forward, back, left, right (move 3 m), up, down (3 m), yaw_left, yaw_right "
    "(turn 30 degrees), finished (say this when you are right above the target).\n"
    'Answer with JSON only, like {{"action": "forward"}}.'
)


def prompt(instruction: str, history: list[str]) -> str:
    return PROMPT.format(instruction=instruction, history=", ".join(history[-HISTORY:]) or "none")


def parse(text: str) -> str | None:
    """The action named in the model's answer, or None when it names none of ACTIONS."""
    m = re.search(r"\{.*?\}", text, re.S)
    if m:
        try:
            action = str(json.loads(m.group(0)).get("action", "")).strip().lower()
            return action if action in ACTIONS else None
        except (json.JSONDecodeError, AttributeError):
            pass
    words = [a for a in ACTIONS if re.search(rf"\b{a}\b", text.lower())]
    return words[0] if len(words) == 1 else None


def step_target(action: str, x: float, y: float, z: float, yaw_deg: float) -> tuple[float, float, float, float]:
    """Where an action takes the drone (NED x, y, z and heading in degrees); body-frame moves turn with the yaw."""
    yaw = math.radians(yaw_deg)
    fwd = {"forward": 1, "back": -1}.get(action, 0) * STEP_M
    right = {"right": 1, "left": -1}.get(action, 0) * STEP_M
    dz = {"down": 1, "up": -1}.get(action, 0) * STEP_M
    dyaw = {"yaw_right": 1, "yaw_left": -1}.get(action, 0) * STEP_DEG
    return (
        x + fwd * math.cos(yaw) - right * math.sin(yaw),
        y + fwd * math.sin(yaw) + right * math.cos(yaw),
        z + dz,
        yaw_deg + dyaw,
    )


def act(model, processor, image, instruction: str, history: list[str]) -> dict:
    """One decision: the model's raw answer, the parsed action (None if unparsable) and the seconds it took."""
    import time

    import torch

    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt(instruction, history)}]}
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    t0 = time.perf_counter()
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    eos = processor.tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])
    with torch.no_grad():
        ids = model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
            eos_token_id=eos,
            pad_token_id=processor.tokenizer.pad_token_id,
        )
    raw = processor.batch_decode(ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0]
    return {"raw": raw, "action": parse(raw), "seconds": time.perf_counter() - t0}


def fly(client, episode: dict, model, processor, frames, time_limit: float, log=None) -> dict:
    """Fly one episode already set up in the simulator with the model choosing every step. An unparsable answer
    keeps the drone where it is and counts as invalid. Returns the episode's record, as modular.fly does."""
    from skyground_vla.scenarios import airsim_nh as nh
    from skyground_vla.sim import airsim as sim

    start = sim.pose(client)["t"]
    history, rec = [], {"finished": False, "model_calls": 0, "operator_asks": 0, "invalid": 0, "model_s": []}
    t = 0.0
    while t < time_limit:
        t = sim.pose(client)["t"] - start
        nh.move_target(client, episode, t)
        client.simPause(True)
        d = act(model, processor, frames()["rgb"], episode["instruction"], history)
        client.simPause(False)
        rec["model_calls"] += 1
        rec["model_s"].append(d["seconds"])
        if log:
            log({"t": round(t, 2), "event": "act", "raw": d["raw"], "action": d["action"]})
        if d["action"] is None:
            rec["invalid"] += 1
            client.hoverAsync().join()
            continue
        history.append(d["action"])
        if d["action"] == "finished":
            rec["finished"] = True
            client.hoverAsync().join()
            break
        s = sim.pose(client)
        state = client.getMultirotorState().kinematics_estimated.position
        x, y, z, yaw = step_target(d["action"], state.x_val, state.y_val, state.z_val, s["yaw"])
        if d["action"].startswith("yaw"):
            client.rotateToYawAsync(yaw, timeout_sec=5).join()
        else:
            client.moveToPositionAsync(x, y, z, SPEED, timeout_sec=5).join()
    rec["seconds"] = round(sim.pose(client)["t"] - start, 2)
    return rec
