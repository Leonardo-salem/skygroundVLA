from skyground_vla.agents import modular


def answer(pred, conf):
    return {"pred": pred, "conf": conf, "seconds": 0.8}


def test_confident_single_box_locks_without_asking():
    assert modular.decide(answer([[1, 2, 3, 4]], 0.9), 0.7, True, lambda b: False) == (True, False)


def test_unsure_answer_goes_to_the_operator():
    assert modular.decide(answer([[1, 2, 3, 4]], 0.5), 0.7, True, lambda b: True) == (True, True)
    assert modular.decide(answer([[1, 2, 3, 4]], 0.5), 0.7, True, lambda b: False) == (False, True)


def test_autonomous_mode_acts_on_every_box():
    assert modular.decide(answer([[1, 2, 3, 4]], 0.1), 0.7, False, lambda b: False) == (True, False)


def test_no_box_or_several_boxes_do_not_lock():
    assert modular.decide(answer(None, 0.9), 0.7, True, lambda b: True) == (False, False)
    assert modular.decide(answer([], 0.9), 0.7, True, lambda b: True) == (False, False)
    assert modular.decide(answer([[1, 2, 3, 4], [5, 6, 7, 8]], 0.9), 0.7, True, lambda b: True) == (False, False)
