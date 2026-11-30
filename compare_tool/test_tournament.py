import random
import statistics

from tournament import Tournament


def _run(n, better):
    t = Tournament(list(range(n)))
    start_total = t.progress()[1]
    while not t.is_done():
        a, b = t.current_pair()
        t.choose('left' if better(a, b) else 'right')
        current, total = t.progress()
        assert total >= current
    return t, start_total


def test_estimate_matches_random_order_mean():
    for n in (10, 26, 40):
        runs = []
        for seed in range(100):
            rank = list(range(n))
            random.Random(seed).shuffle(rank)
            t, est = _run(n, lambda a, b: rank[a] < rank[b])
            runs.append(t.comparison_count)
        assert abs(est - statistics.mean(runs)) <= 0.05 * est


def test_progress_ends_at_total():
    t, _ = _run(26, lambda a, b: a < b)
    assert t.progress() == (t.comparison_count, t.comparison_count)


def test_undo_restores_estimate():
    t = Tournament(list(range(26)))
    before = t.progress()
    t.choose('left')
    t.undo()
    assert t.progress() == before
