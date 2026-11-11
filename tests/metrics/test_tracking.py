from skyground_vla.metrics.tracking import lock, on_target, outcome, right, survival

BOX = [100, 100, 112, 112]


def test_on_target_uses_the_box_centre():
    assert on_target([95, 95, 115, 115], BOX)  # loose box, right vehicle
    assert not on_target([120, 100, 132, 112], BOX)  # the neighbour
    assert not on_target(None, BOX)


def test_survival_counts_frames_after_the_seed():
    truths = [BOX] * 6
    r = survival([BOX] * 6, truths, hold=2)
    assert r == {"on_target": 1.0, "frames_to_loss": 5, "survived": True}


def test_lost_starts_where_the_run_off_target_begins():
    off = [300, 300, 310, 310]
    preds = [BOX, BOX, BOX, off, None, off, BOX]
    r = survival(preds, [BOX] * 7, hold=2)
    # frames 1-2 on target, lost from frame 3 on: two frames survived
    assert r["frames_to_loss"] == 2 and not r["survived"]
    assert r["on_target"] == 3 / 6


def test_short_drop_is_not_a_loss():
    preds = [BOX, BOX, None, BOX, BOX]
    assert survival(preds, [BOX] * 5, hold=2)["survived"]


def test_lock_kinds():
    assert lock([[95, 95, 115, 115]], BOX) == "right"
    assert lock([[200, 200, 210, 210]], BOX) == "wrong"
    assert lock([], BOX) == "none" and lock(None, BOX) == "unparsed"
    assert lock([BOX, BOX], BOX) == "several"
    assert lock([BOX], None) == "wrong" and lock([], None) == "none"


def test_outcome_at_a_threshold():
    rows = [
        {"track": 1, "lock": "right", "survived": True, "conf_mean": 0.9},
        {"track": 2, "lock": "right", "survived": False, "conf_mean": 0.8},
        {"track": 3, "lock": "wrong", "survived": False, "conf_mean": 0.4},
        {"track": 4, "lock": "none", "conf_mean": 0.7},
        {"track": None, "lock": "none", "conf_mean": 0.95},
    ]
    assert [right(r) for r in rows] == [True, True, False, False, True]
    o = outcome(rows, "mean", 0.5)
    assert (o["n"], o["asked"], o["right_lock"], o["wrong_lock"], o["no_lock"]) == (4, 25.0, 50.0, 0.0, 25.0)
    assert o["tracked"] == 25.0 and o["no_target_none"] == 100.0
    assert outcome(rows, "mean", None)["asked"] == 100.0
    assert outcome(rows, "mean", 0.0)["asked"] == 0.0
