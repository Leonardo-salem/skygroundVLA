# Reading

For each component built: 3 to 5 lines on how it works and 1 to 3 links to read.

## RefDrone scoring (`skyground_vla/metrics/refdrone.py`)

Each expression is scored on its own. Predicted and target boxes are matched greedily: take the pair with the
highest IoU, count a TP if it is at least 0.5, remove both, repeat. Leftover predictions are FPs, leftover targets
FNs; on a no-target expression any answer box is one FP and no box is a TN. Instance metrics pool these counts over
all expressions; image metrics give an expression credit only when every box is right (instance F1 of 1.0).

- RefDrone paper, section 3.5: https://arxiv.org/abs/2502.00392
- The original code: https://github.com/sunzc-sunny/refdrone/blob/main/mmdet/evaluation/metrics/refdrone_metric.py

## Zero-shot grounding with Qwen3.5 (`prompts.py`, `inference.py`, `eval.py`)

Qwen's vision-language models are trained to answer grounding prompts with a JSON list of `{"bbox_2d": [x1, y1, x2,
y2], "label": ...}` objects, coordinates on a 0-1000 grid of the image width and height. The image is resized to a
pixel cap and cut into 16 px patches; 2 x 2 patches merge into one LLM token, so 1 MP is about 1,000 visual tokens.
Generation is greedy and stops at `<|im_end|>`; boxes are mapped back to original pixels before scoring.

- Qwen3-VL technical report (grounding format): https://arxiv.org/abs/2511.21631
- Qwen2.5-VL cookbook, spatial understanding: https://github.com/QwenLM/Qwen2.5-VL/blob/main/cookbooks/spatial_understanding.ipynb

## Tracking a box through a clip (`tracking.py`, `metrics/tracking.py`)

CSRT is a correlation-filter tracker: it learns a filter from the target patch (HOG and colour features, weighted by
a spatial reliability map) and finds the filter's peak in each new frame, updating as it goes; no training, CPU only.
SAM 2 segments the prompted object in every frame: a memory bank of past frames' features and masks conditions each
new frame's mask, and an occlusion head says when the object is gone. The box is the mask's extent. On 11 px aerial
vehicles IoU is too strict, so a frame is on target when the tracker's box centre lies inside the true box.

- CSRT (Lukezic et al., CVPR 2017): https://arxiv.org/abs/1611.08461
- SAM 2 (Ravi et al., 2024): https://arxiv.org/abs/2408.00714

## Confidence and asking the operator (`inference.GreedyLogprobs`, `metrics/selective.py`)

Greedy decoding already computes every answer token's probability; a logits processor keeps the chosen token's
log-probability, and the answer's confidence is their geometric mean (or the least sure token's). Selective
prediction sorts answers by confidence and answers only the top share: the risk-coverage curve plots accuracy against
that share, its area (AURC) summarizes how well the confidence ranks right above wrong, and the operator threshold is
the lowest confidence that keeps the answered share at the target accuracy.

- Selective classification (Geifman and El-Yaniv, NeurIPS 2017): https://arxiv.org/abs/1705.08500
- Language models (mostly) know what they know (Kadavath et al., 2022): https://arxiv.org/abs/2207.05221

## AirSim (`scripts/airsim.sh`, `sim/airsim.py`)

An Unreal Engine plugin that simulates a multirotor (or car) with a simple flight controller and exposes it over an
RPC API on port 41451: arm, take off, move by position or velocity, and render any camera as RGB, depth,
segmentation or "infrared". The infrared view is not physics: it draws each object's segmentation ID as its grey
level, so heat is whatever ID the client assigns by object name. Packaged worlds run without a display with
`-RenderOffScreen` (Vulkan); simulation time can be paused while a slow model answers.

- AirSim (Shah et al., 2017): https://arxiv.org/abs/1705.05065
- API reference: https://microsoft.github.io/AirSim/apis/ and image types https://microsoft.github.io/AirSim/image_apis/

## Isaac Sim, Pegasus and PX4 (`scripts/d4b_*.py`, `serve.py`)

Isaac Sim renders USD scenes with RTX and simulates physics with PhysX. Pegasus adds multirotors whose motors, IMU,
GPS, barometer and magnetometer are simulated in Python at 250 Hz and exchanged with PX4 over MAVLink. PX4 is the
autopilot of real drones, here built for software-in-the-loop and run in lockstep with the simulator, so a slower
simulator only stretches wall time. Our script commands it like a ground station: arm, take off, then offboard
velocity setpoints. Camera boxes of parked objects can be computed by projecting their 3D boxes with the frame's
camera parameters, much cheaper than instance masks in a large scene.

- Pegasus Simulator (Jacinto et al., 2023): https://arxiv.org/abs/2307.05263
- PX4 offboard control: https://docs.px4.io/v1.14/en/flight_modes/offboard.html
- Isaac Sim documentation: https://docs.isaacsim.omniverse.nvidia.com/

## Following a target from the air (`control/follow.py`, `control/tracker.py`, `agents/modular.py`)

Image-based visual servoing: the error is where the target sits in the picture, and the controller moves the camera
to null it. A downward camera fixed to a multirotor's body tilts whenever the drone accelerates (a multirotor tilts to
push sideways), so the picture shifts with the attitude, not only the position; the pixel is therefore turned into a
ray, rotated by the drone's attitude and cut with the ground before aiming, and commands change slowly enough to
keep the tilt small. Between model answers a short-term tracker (CSRT: a correlation filter that learns which
channels and which part of the box to trust) holds the box; it cannot know it has drifted, so the model is asked
again on the way down. The suite's tasks and success rule follow DroneCATS.

- CSRT (Lukezic et al., CVPR 2017): https://arxiv.org/abs/1611.08461
- DroneCATS (NAVER Cloud, 2026): https://arxiv.org/abs/2609.01404


## Learning to fly from a privileged expert (`agents/expert.py`, `control/actions.py`)

Imitation learning needs demonstrations: states paired with the right action. In a simulator a scripted expert can
read the true state (where the target is) and act well; the student sees only its camera and learns to copy the
expert's actions. The expert must act only on what the student could infer, or the student learns to guess. Copying
alone drifts: a small mistake leads to states the expert never visited. DAgger fixes this by flying the student and
having the expert label the states it reaches, then retraining on all of it. Our words are velocities held for a step,
so the expert decides from where the drone would stop if it braked now, including the autopilot's lag.

- Learning by Cheating (Chen et al., CoRL 2019): https://arxiv.org/abs/1912.12294
- DAgger (Ross, Gordon and Bagnell, AISTATS 2011): https://arxiv.org/abs/1011.0686
- Room-to-Room, shortest-path expert actions (Anderson et al., CVPR 2018): https://arxiv.org/abs/1711.07280

## Learning from success alone (`scripts/d6_rl.py`, `rl.py`)

Reinforcement learning with a binary reward: fly the same episode several times with actions sampled from the
policy, score each flight 1 (success) or 0, and make the actions of the better flights more likely. GRPO uses the
group itself as the baseline: a flight's advantage is its reward minus the group's mean, over the group's spread, so
no value network is needed, and a group where every flight succeeds (or fails) teaches nothing. PPO's clipped ratio
keeps one update close to the policy that flew; DAPO raises the upper clip so rare good actions can grow. It needs a
policy that already succeeds sometimes, which imitation and DAgger provide.

- GRPO, DeepSeekMath (Shao et al., 2024): https://arxiv.org/abs/2402.03300
- SimpleVLA-RL (Li et al., 2025): https://arxiv.org/abs/2509.09674
- DAPO (Yu et al., 2025): https://arxiv.org/abs/2503.14476
