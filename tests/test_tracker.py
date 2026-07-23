from weapon_detector.tracker import StreakConfirmer


def test_confirms_only_after_required_streak():
    confirmer = StreakConfirmer(required_streak=3)
    assert confirmer.update(True) is False
    assert confirmer.update(True) is False
    assert confirmer.update(True) is True  # 3rd consecutive frame confirms.
    assert confirmer.update(True) is True  # Stays confirmed while it persists.


def test_resets_on_a_clean_frame():
    confirmer = StreakConfirmer(required_streak=2)
    assert confirmer.update(True) is False
    confirmer.update(False)  # Clean frame breaks the streak.
    assert confirmer.streak == 0
    assert confirmer.update(True) is False


def test_required_streak_of_one_confirms_immediately():
    confirmer = StreakConfirmer(required_streak=1)
    assert confirmer.update(True) is True


def test_required_streak_cannot_be_less_than_one():
    confirmer = StreakConfirmer(required_streak=0)
    assert confirmer.required_streak == 1
