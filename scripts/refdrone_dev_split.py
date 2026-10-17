"""Writes skyground_vla/data/refdrone_dev.txt, the RefDrone dev images. Run once; the list is tracked."""

from skyground_vla.data import refdrone

files = [s["file_name"] for s in refdrone.read_official("train")]
with open(refdrone.DEV_LIST, "w") as f:
    f.write("\n".join(refdrone.dev_images(files)) + "\n")
