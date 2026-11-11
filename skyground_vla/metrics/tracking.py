"""Track survival (#76): is the tracker still on the target? Aerial vehicles are about 11 px, where a box a few pixels
off fails IoU 0.5, so a frame counts as on target when the tracker's box centre lies inside the true box.
"""

HOLD = 10  # frames off target in a row that count as lost (1 s at 10 fps)


def on_target(pred: list[float] | None, truth: list[float]) -> bool:
    if pred is None:
        return False
    cx, cy = (pred[0] + pred[2]) / 2, (pred[1] + pred[3]) / 2
    return truth[0] <= cx <= truth[2] and truth[1] <= cy <= truth[3]


def survival(preds: list, truths: list, hold: int = HOLD) -> dict:
    """Over the frames after the seed: the share on target, and the frames until the first `hold` frames in a row
    off target began (all of them if that never happens)."""
    hits = [on_target(p, t) for p, t in zip(preds[1:], truths[1:], strict=True)]
    lost, run = len(hits), 0
    for i, hit in enumerate(hits):
        run = 0 if hit else run + 1
        if run == hold:
            lost = i + 1 - hold
            break
    return {"on_target": sum(hits) / len(hits), "frames_to_loss": lost, "survived": lost == len(hits)}


def summary(rows: list[dict]) -> dict:
    """Survival of tracker episodes, in percent and mean frames to loss."""
    n = len(rows)
    return {
        "n": n,
        "on_target": round(100 * sum(r["on_target"] for r in rows) / n, 2),
        "survived": round(100 * sum(r["survived"] for r in rows) / n, 2),
        "frames_to_loss": round(sum(r["frames_to_loss"] for r in rows) / n, 1),
    }


def lock(pred: list | None, truth: list[float] | None) -> str:
    """What an answer locks on: "right" or "wrong" (one box, its centre inside the target's true box or not), "none",
    "several" or "unparsed". On a no-target query (truth None) any single box is "wrong"."""
    if pred is None:
        return "unparsed"
    if not pred:
        return "none"
    if len(pred) > 1:
        return "several"
    return "right" if truth is not None and on_target(pred[0], truth) else "wrong"


def right(row: dict) -> bool:
    """Right for the operator threshold: a right lock, or "none" on a no-target query."""
    return row["lock"] == "right" or (row["track"] is None and row["lock"] == "none")


def outcome(rows: list[dict], kind: str, threshold: float | None) -> dict:
    """Find and track at a confidence threshold (#77), in percent of the target and of the no-target queries. Below
    the threshold the operator is asked; no threshold (None) means the model is never trusted alone."""

    def answered(r):
        return threshold is not None and r[f"conf_{kind}"] >= threshold

    def pct(rs, f):
        return round(100 * sum(map(f, rs)) / len(rs), 2) if rs else None

    targets = [r for r in rows if r["track"] is not None]
    empty = [r for r in rows if r["track"] is None]
    return {
        "n": len(targets),
        "asked": pct(targets, lambda r: not answered(r)),
        "right_lock": pct(targets, lambda r: answered(r) and r["lock"] == "right"),
        "wrong_lock": pct(targets, lambda r: answered(r) and r["lock"] == "wrong"),
        "no_lock": pct(targets, lambda r: answered(r) and r["lock"] not in ("right", "wrong")),
        "tracked": pct(targets, lambda r: answered(r) and r["lock"] == "right" and r["survived"]),
        "n_no_target": len(empty),
        "no_target_none": pct(empty, lambda r: answered(r) and r["lock"] == "none"),
        "no_target_asked": pct(empty, lambda r: not answered(r)),
    }
