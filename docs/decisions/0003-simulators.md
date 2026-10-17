# 0003 Simulators

Context: closed-loop drone work (Level 2, the VLA) needs a simulator. DroneCATS (arXiv 2609.01404) measures
multimodal LLMs, including our base model family, in AirSim with published success rates; Isaac Sim with Pegasus and
PX4 is more realistic and closer to the product's autopilot stack.

Decision (owner, 2026-10-17): both, AirSim first for numbers comparable with published ones (DroneCATS as is once
released, otherwise AirSim/Colosseum with the same API), then Isaac Sim + Pegasus + PX4 for realism and demos.

Consequences: benchmark numbers come from AirSim; the same systems are then shown in Isaac Sim. Two simulator setups
to maintain. Thermal in simulation is synthetic and labelled as such.
