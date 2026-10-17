# 0001 Repositories

Context: Phase 1 (thermoground) is finished and must stay readable as it is; the drone work will grow (more sensors,
simulators, multi-drone behaviour).

Decision: a new repository, skygroundVLA, for all drone work. thermoground is frozen at tag v1.0-phase1. Code needed
from it is copied and rewritten into this repo's structure (not imported as a dependency), with the source noted in
the notebook. A later deployment repository (ROS 2, TensorRT) will depend on this one, never the other way round.

Consequences: thermoground never changes; this repo is self-contained and free to restructure. A bug fixed here is
not fixed in thermoground; that is acceptable for a frozen research repo.
