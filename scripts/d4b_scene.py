"""D4b's scene (#101): park cars at random spots in Isaac Sim's Rivermark car park and write their poses, with a
clear take-off point, to a JSON file that scripts/d4b_flight.py loads. Each car stands on the ground found by a
physics ray cast, which needs a running simulation; the flight then loads the cars without physics, so this is done
once, here. Cars are NVIDIA's driving-simulation vehicle models; all assets stream from NVIDIA's public asset store.

    HOME=data/sim/isaac-home OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=. data/venv-isaac/bin/python scripts/d4b_scene.py \
        --out data/sim/rivermark_cars.json
"""

import argparse
import json
import math
import random

p = argparse.ArgumentParser(description="Park cars in Rivermark for the D4b flight.")
p.add_argument("--cars", type=int, default=14)
p.add_argument("--spread", type=float, default=30.0, help="cars within +-spread metres of the scene origin")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
args = p.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import carb  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.utils.stage import is_stage_loading, open_stage  # noqa: E402
from omni.physx import get_physx_scene_query_interface  # noqa: E402

ASSETS = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/"
SCENE = ASSETS + "Isaac/Environments/Outdoor/Rivermark/rivermark.usd"
MODELS = [
    "honey/drop/2022",
    "honey/grand/2024",
    "honey/ohm/2024",
    "honey/purpose/2023",
    "tri/auto_01/2023",
    "tri/police_01/2023",
    "tri/security_01/2023",
    "honey/purpose_boxtruck_moving/2023",
]
GAP = 7.0  # metres between parked cars

open_stage(SCENE)
while is_stage_loading():
    app.update()
world = World(stage_units_in_meters=1.0)
world.reset()
world.step(render=False)
query = get_physx_scene_query_interface()


def ground(x, y):
    """Height of the first surface below (x, y) and the prim it belongs to, or (None, "")."""
    hit = query.raycast_closest(carb.Float3(x, y, 200.0), carb.Float3(0.0, 0.0, -1.0), 400.0)
    return (hit["position"][2], hit["collision"]) if hit["hit"] else (None, "")


rng = random.Random(args.seed)
cars = []
while len(cars) < args.cars:
    x, y = rng.uniform(-args.spread, args.spread), rng.uniform(-args.spread, args.spread)
    if any(math.hypot(x - c["x"], y - c["y"]) < GAP for c in cars):
        continue
    z, _ = ground(x, y)
    if z is None:
        continue
    model = rng.choice(MODELS)
    yaw = rng.choice([30.0, 210.0, 120.0, 300.0]) + rng.uniform(-5, 5)  # along the car park's rows
    cars.append({"model": model, "x": x, "y": y, "z": z, "yaw": yaw})
start = None
for sx in range(-40, -10, 2):
    sz, what = ground(float(sx), -8.0)
    on_paving = any(t in str(what).lower() for t in ("piece", "road", "drivable"))
    if sz is not None and on_paving and all(math.hypot(sx - c["x"], -8.0 - c["y"]) > 6 for c in cars):
        start = [float(sx), -8.0, float(sz)]
        break
with open(args.out, "w") as f:
    json.dump({"scene": SCENE, "seed": args.seed, "start": start, "cars": cars}, f, indent=1)
print(f"{len(cars)} cars, start {start} -> {args.out}", flush=True)
app.close()
