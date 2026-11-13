"""D4b (#101): a PX4 drone in Isaac Sim (Pegasus) over a car park, the grounding model in the loop, recorded.

Isaac Sim's Python environment (data/venv-isaac) cannot load our model, so the model answers from
`python -m skyground_vla.serve` on localhost; runs/d4b_flight.sh starts both. The scene is Pegasus's flat plane with
the Rivermark city referenced on top for its looks (its physics removed: the drone only has to see it) and the parked
cars of --scene. PX4 runs in lockstep with the simulator, takes off, and flies east at a fixed height and speed under
offboard velocity commands from this script. A downward camera renders --fps frames per simulated second. Every --ask
simulated seconds the model gets the current frame and a sentence about the cars, written from their boxes (each parked car's 3D
box projected through the camera's pose and lens of that frame) as M3OT's queries are, and the simulator waits for the answer. The box then follows the
picked car through the next frames.

    PYTHONPATH=. data/venv-isaac/bin/python scripts/d4b_flight.py --out runs/d4b_flight/rgb
"""

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import threading
import time
import urllib.request

p = argparse.ArgumentParser(description="PX4 flight in Isaac Sim with the grounding model in the loop (#101).")
p.add_argument("--scene", default="data/sim/rivermark_cars.json", help="scene URL, parked cars and start point")
p.add_argument("--height", type=float, default=50.0, help="metres above the car park")
p.add_argument("--speed", type=float, default=4.0, help="m/s, east")
p.add_argument("--seconds", type=float, default=30.0, help="simulated seconds of flight, after take-off")
p.add_argument("--fps", type=float, default=30.0, help="camera frames per simulated second")
p.add_argument("--ask", type=float, default=2.0, help="simulated seconds between questions")
p.add_argument("--server", default="http://127.0.0.1:8765/answer")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--window", action="store_true", help="open Isaac Sim's window (a machine with a screen)")
p.add_argument("--check", action="store_true", help="also compare projected boxes with instance masks (slow)")
p.add_argument("--out", required=True)
args = p.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp(
    {"headless": not args.window, "width": 1280 if args.window else 640, "height": 720 if args.window else 512}
)

import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.api.world import World  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage, is_stage_loading  # noqa: E402
from pegasus.simulator.logic.backends.px4_mavlink_backend import PX4MavlinkBackend, PX4MavlinkBackendConfig  # noqa: E402
from pegasus.simulator.logic.interface.pegasus_interface import PegasusInterface  # noqa: E402
from pegasus.simulator.logic.vehicles.multirotor import Multirotor, MultirotorConfig  # noqa: E402
from pegasus.simulator.params import ROBOTS, SIMULATION_ENVIRONMENTS  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: E402
from pymavlink import mavutil  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from skyground_vla.data import m3ot  # noqa: E402
from skyground_vla.metrics.tracking import lock  # noqa: E402
from skyground_vla.serve import encode_image  # noqa: E402

VEHICLES = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/NVIDIA/dsready_content/nv_content/common_assets/vehicles/"
W, H = 640, 512
MIN_AREA = 30
GREEN, RED, WHITE, GREY = (60, 220, 90), (235, 70, 70), (255, 255, 255), (170, 178, 190)
PHYSICS = (UsdPhysics.CollisionAPI, UsdPhysics.RigidBodyAPI, UsdPhysics.MeshCollisionAPI, UsdPhysics.MassAPI)


def strip_physics(stage, root):
    """Remove physics from everything under root: the city and the cars are only seen, never touched."""
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        for api in PHYSICS:
            if prim.HasAPI(api):
                prim.RemoveAPI(api)


def mask_boxes(ids, mapping):
    """{car name: [x1, y1, x2, y2]} from the instance mask: exact but slow in a large scene (used by --check only)."""
    present = set(np.unique(ids).tolist())
    boxes = {}
    for key, path in mapping.items():
        parts = str(path).split("/")
        if int(key) not in present or len(parts) <= 3 or parts[2] != "cars":
            continue
        ys, xs = np.nonzero(ids == int(key))
        b = boxes.get(parts[3], [1e9, 1e9, -1, -1])
        boxes[parts[3]] = [min(b[0], xs.min()), min(b[1], ys.min()), max(b[2], xs.max() + 1), max(b[3], ys.max() + 1)]
    return {c: [float(v) for v in b] for c, b in boxes.items()}


def car_corners(stage, names):
    """{car name: 8 x 3 world corners of its oriented 3D box}; the cars are parked, so this is done once."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    out = {}
    for name in names:
        box = cache.ComputeWorldBound(stage.GetPrimAtPath(f"/World/cars/{name}"))
        lo, hi, m = box.GetRange().GetMin(), box.GetRange().GetMax(), box.GetMatrix()
        local = [Gf.Vec3d(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        out[name] = np.array([list(m.Transform(c)) for c in local])
    return out


def car_boxes(corners, params):
    """{car name: [x1, y1, x2, y2]} of the cars in view: their 3D boxes projected with the frame's camera parameters,
    clipped to the image. Occlusion is ignored: in an open car park a parked car is rarely hidden from 50 m."""
    view = np.array(params["cameraViewTransform"]).reshape(4, 4)
    proj = np.array(params["cameraProjection"]).reshape(4, 4)
    boxes = {}
    for name, pts in corners.items():
        clip = np.hstack([pts, np.ones((8, 1))]) @ view @ proj
        if (clip[:, 3] <= 0).any():
            continue
        ndc = clip[:, :2] / clip[:, 3:4]
        u, v = (ndc[:, 0] + 1) / 2 * W, (1 - ndc[:, 1]) / 2 * H
        b = [max(u.min(), 0.0), max(v.min(), 0.0), min(u.max(), W), min(v.max(), H)]
        if b[2] > b[0] and b[3] > b[1] and (b[2] - b[0]) * (b[3] - b[1]) >= MIN_AREA:
            boxes[name] = [float(x) for x in b]
    return boxes


def car_at(box, boxes):
    """The car whose box contains the centre of box, if any."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    for c, b in boxes.items():
        if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]:
            return c
    return None


def ask(expr, image):
    body = json.dumps({"expr": expr, "images": {"rgb": encode_image(image)}}).encode()
    req = urllib.request.Request(args.server, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def render(rgb, t, height, shown, boxes):
    frame = Image.new("RGB", (1280, 720), (18, 22, 28))
    view = rgb.resize((900, 720), Image.BICUBIC)
    k = 900 / W
    font = ImageFont.load_default
    if shown:
        d = ImageDraw.Draw(view)
        target = boxes.get(shown["target_car"]) if shown["target_car"] else None
        pick = boxes.get(shown["pick_car"]) if shown["pick_car"] else (shown["pred"] if shown["fresh"] else None)
        if target:
            d.rectangle([v * k for v in target], outline=WHITE, width=2)
        if pick:
            d.rectangle([v * k for v in pick], outline=GREEN if shown["right"] else RED, width=4)
    frame.paste(view, (0, 0))
    draw = ImageDraw.Draw(frame)
    x = 915
    draw.text((x, 16), f"Isaac Sim + PX4, {height:.0f} m, t = {t:4.1f} s", fill=GREY, font=font(20))
    if shown:
        draw.text((x, 60), "Question:", fill=GREY, font=font(22))
        lines, line = [], ""
        for w in shown["expr"].split():
            if len(line + " " + w) > 20:
                lines.append(line)
                line = w
            else:
                line = (line + " " + w).strip()
        lines.append(line)
        for i, ln in enumerate(lines):
            draw.text((x, 90 + 36 * i), ln, fill=WHITE, font=font(32))
        y = 100 + 36 * len(lines)
        draw.text(
            (x, y),
            "Model: right car" if shown["right"] else "Model: wrong car",
            fill=GREEN if shown["right"] else RED,
            font=font(30),
        )
        draw.text((x, y + 42), f"confidence {shown['conf']:.2f}", fill=GREY, font=font(20))
        draw.text((x, y + 70), f"answered in {shown['seconds']:.2f} s (simulator waited)", fill=GREY, font=font(18))
        draw.text((x, y + 110), "white box: the true car", fill=GREY, font=font(18))
        draw.text((x, y + 134), "coloured box: the model's pick", fill=GREY, font=font(18))
    draw.text((x, 680), "PX4 autopilot, software in the loop", fill=GREY, font=font(16))
    return frame


scene = json.load(open(args.scene))
pg = PegasusInterface()
pg._world = World(**pg._world_settings)
world = pg.world
pg.load_environment(SIMULATION_ENVIRONMENTS["Flat Plane"])
add_reference_to_stage(scene["scene"], "/World/rivermark")
for i, c in enumerate(scene["cars"]):
    prim = add_reference_to_stage(VEHICLES + c["model"] + "/main.usd", f"/World/cars/car_{i:02d}")
    xf = UsdGeom.XformCommonAPI(prim)
    xf.SetTranslate(Gf.Vec3d(c["x"], c["y"], c["z"]))
    xf.SetRotate(Gf.Vec3f(0, 0, c["yaw"]))
while is_stage_loading():
    app.update()
stage = omni.usd.get_context().get_stage()
strip_physics(stage, "/World/rivermark")
strip_physics(stage, "/World/cars")
ground = scene["start"][2]
cfg = MultirotorConfig()
cfg.backends = [
    PX4MavlinkBackend(
        PX4MavlinkBackendConfig(
            {
                "vehicle_id": 0,
                "px4_autolaunch": True,
                "px4_dir": pg.px4_path,
                "px4_vehicle_model": pg.px4_default_airframe,
            }
        )
    )
]
drone = Multirotor(
    "/World/quadrotor",
    ROBOTS["Iris"],
    0,
    [scene["start"][0], scene["start"][1], 0.07],
    Rotation.from_euler("XYZ", [0, 0, 0], degrees=True).as_quat(),
    config=cfg,
)
cam = UsdGeom.Camera.Define(stage, "/World/quadrotor/body/down_cam")
cam.GetFocalLengthAttr().Set(10.48)  # with the 20.955 mm aperture: 90 degrees across, as in AirSim (D4a)
cam.GetHorizontalApertureAttr().Set(20.955)
cam.GetVerticalApertureAttr().Set(20.955 * H / W)
cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.1, 1000.0))
UsdGeom.XformCommonAPI(cam).SetTranslate(Gf.Vec3d(0, 0, -0.15))
UsdGeom.XformCommonAPI(cam).SetRotate(Gf.Vec3f(0, 0, -90))
rp = rep.create.render_product("/World/quadrotor/body/down_cam", (W, H))
rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
rgb_ann.attach(rp)
cam_ann = rep.AnnotatorRegistry.get_annotator("camera_params")
cam_ann.attach(rp)
if args.check:
    inst_ann = rep.AnnotatorRegistry.get_annotator("instance_id_segmentation", init_params={"colorize": False})
    inst_ann.attach(rp)
corners = car_corners(stage, [f"car_{i:02d}" for i in range(len(scene["cars"]))])
world.reset()
state = {"phase": "boot", "log": []}


def pilot():
    m = mavutil.mavlink_connection("udpin:0.0.0.0:14540")
    m.wait_heartbeat(timeout=180)
    for name, value in (
        ("COM_RC_IN_MODE", 4),
        ("NAV_RCL_ACT", 0),
        ("NAV_DLL_ACT", 0),
        ("COM_OF_LOSS_T", 5.0),
        ("MIS_TAKEOFF_ALT", args.height + ground),
    ):
        kind = (
            mavutil.mavlink.MAV_PARAM_TYPE_REAL32 if isinstance(value, float) else mavutil.mavlink.MAV_PARAM_TYPE_INT32
        )
        m.mav.param_set_send(m.target_system, m.target_component, name.encode(), float(value), kind)
        time.sleep(0.3)
    for _ in range(60):
        m.mav.command_long_send(
            m.target_system, m.target_component, mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0
        )
        ack = m.recv_match(type="COMMAND_ACK", blocking=True, timeout=3)
        if ack and ack.command == mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM and ack.result == 0:
            break
        time.sleep(2)
    m.mav.command_long_send(
        m.target_system,
        m.target_component,
        mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
        0,
        0,
        0,
        0,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
    )
    state["phase"] = "takeoff"
    while drone.state.position[2] - ground < args.height - 1.0:
        time.sleep(0.2)
    # PX4 accepts offboard control only after a steady stream of setpoints: stream for 2 simulated seconds, then
    # switch, and count it only once its heartbeat reports the offboard mode (main mode 6).
    t_stream = world.current_time
    while state["phase"] != "done":
        m.mav.set_position_target_local_ned_send(
            0,
            m.target_system,
            m.target_component,
            mavutil.mavlink.MAV_FRAME_LOCAL_NED,
            0b0000111111000111,
            0,
            0,
            0,
            0,
            args.speed,
            0,
            0,
            0,
            0,
            0,
            0,
        )
        if state["phase"] == "takeoff" and world.current_time - t_stream > 2.0:
            m.mav.command_long_send(
                m.target_system, m.target_component, mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0, 1, 6, 0, 0, 0, 0, 0
            )
            beat = m.recv_match(type="HEARTBEAT", blocking=True, timeout=1)
            if beat and (beat.custom_mode >> 16) & 0xFF == 6:
                state["phase"] = "offboard"
        time.sleep(0.1)


threading.Thread(target=pilot, daemon=True).start()
os.makedirs(args.out, exist_ok=True)
video = subprocess.Popen(
    [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-r",
        str(args.fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "28",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        os.path.join(args.out, "flight.mp4"),
    ],
    stdin=subprocess.PIPE,
)
rng = random.Random(args.seed)
omni.timeline.get_timeline_interface().play()
t_boot, steps, renders = time.time(), 0, 0
fly_t0 = fly_wall0 = None
next_frame = next_ask = 0.0
waited, rows, shown = 0.0, [], None
while True:
    t = world.current_time
    flying = state["phase"] == "offboard"
    if flying and fly_t0 is None:
        fly_t0, fly_wall0 = t + 2.0, None  # let the drone settle into the cruise first
    if fly_t0 is not None and t >= fly_t0 and fly_wall0 is None:
        fly_wall0, next_frame, next_ask = time.time(), t, t
    do_render = fly_wall0 is not None and t >= next_frame - 1e-9
    world.step(render=do_render or (fly_wall0 is None and steps % 50 == 0))
    steps += 1
    if fly_wall0 is None:
        if time.time() - t_boot > 900:
            raise SystemExit("no take-off within 15 minutes")
        continue
    if not do_render:
        continue
    renders += 1
    next_frame += 1 / args.fps
    rgb = Image.fromarray(rgb_ann.get_data()[:, :, :3])
    boxes = car_boxes(corners, cam_ann.get_data())
    if args.check and renders % 15 == 1:
        seg = inst_ann.get_data()
        exact = mask_boxes(seg["data"], seg["info"]["idToLabels"])
        print(
            "CHECK",
            {c: [round(v) for v in boxes[c]] + [round(v) for v in exact[c]] for c in boxes if c in exact},
            flush=True,
        )
    rel = t - fly_t0
    if t >= next_ask - 1e-9:
        next_ask += args.ask
        q = m3ot.question(list(boxes.values()), W, H, rng)
        if q:
            kind, expr, target = q
            target_car = next(c for c, b in boxes.items() if b == target)
            w0 = time.time()
            ans = ask(expr, rgb)
            waited += time.time() - w0
            pred = ans["pred"]
            right = lock(pred, target) == "right"
            pick_car = car_at(pred[0], boxes) if pred and len(pred) == 1 else None
            shown = {
                "expr": expr,
                "target_car": target_car,
                "pick_car": pick_car,
                "pred": pred[0] if pred else None,
                "right": right,
                "conf": ans["conf_mean"],
                "seconds": ans["seconds"],
                "fresh": True,
            }
            rows.append(
                {
                    "t": round(rel, 2),
                    "type": kind,
                    "expr": expr,
                    "target": target,
                    "cars": len(boxes),
                    "raw": ans["raw"],
                    "pred": pred,
                    "lock": lock(pred, target),
                    "conf_mean": round(ans["conf_mean"], 4),
                    "conf_min": round(ans["conf_min"], 4),
                    "model_s": round(ans["seconds"], 3),
                    "round_trip_s": round(time.time() - w0, 3),
                    "position": [round(float(v), 2) for v in drone.state.position],
                }
            )
    frame = render(rgb, rel, drone.state.position[2] - ground, shown, boxes)
    if shown:
        shown["fresh"] = False
    video.stdin.write(frame.tobytes())
    if rel >= args.seconds:
        break
wall = time.time() - fly_wall0
simulated = world.current_time - fly_t0
state["phase"] = "done"
video.stdin.close()
video.wait()
omni.timeline.get_timeline_interface().stop()
with open(os.path.join(args.out, "questions.jsonl"), "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows)
lat = sorted(r["model_s"] for r in rows)
metrics = {
    **vars(args),
    "physics_hz": round(1 / world.get_physics_dt()),
    "flight": {
        "sim_s": round(simulated, 2),
        "wall_s": round(wall, 1),
        "model_wait_s": round(waited, 1),
        "sim_s_per_wall_s": round(simulated / wall, 3),
        "sim_s_per_wall_s_without_model": round(simulated / (wall - waited), 3),
        "frames": renders,
    },
    "model_s": {"median": round(statistics.median(lat), 3), "p90": round(lat[int(0.9 * (len(lat) - 1))], 3)}
    if lat
    else None,
    "questions": len(rows),
    "right_lock": round(100 * sum(r["lock"] == "right" for r in rows) / len(rows), 2) if rows else None,
    "cars_per_question": round(statistics.mean(r["cars"] for r in rows), 1) if rows else None,
}
with open(os.path.join(args.out, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=1)
print(
    json.dumps({k: metrics[k] for k in ("flight", "model_s", "questions", "right_lock", "cars_per_question")}),
    flush=True,
)
app.close()
