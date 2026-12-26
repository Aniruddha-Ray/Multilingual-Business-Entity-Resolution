import numpy as np
import pytest
from failure_fix_inference99 import route_core, decode


def test_route_preserves_present_unknown_and_excluded_pairs():
    core = np.full(6, .2)
    teachers = np.array([[.5]*4, [.5]*4, [.5]*4, [.01]*4, [.99]*4], np.float32)
    result = route_core(core, [.8, .9, .7], [0, 1, 2, 3, 4], teachers,
                        [True, False, True, True, True], [0, 0, 1, 0, 0, 0], ['india', 'france'])
    np.testing.assert_allclose(result, [.8, .2, .2, .2, .2, .2])
    np.testing.assert_array_equal(core, np.full(6, .2))


def test_route_rejects_misaligned_head():
    with pytest.raises(ValueError, match='prior gate'):
        route_core([.2], [], [0], [[.5]*4], [True], [0], ['us'])


def test_empty_route_and_pools():
    np.testing.assert_array_equal(route_core([], [], [], np.empty((0, 4)), [], np.array([], int), []), [])
    p = [(np.array([], str), np.array([], int), np.array([]), .65)] * 4
    assert len(decode(p)['selected_ids']) == 0


def test_branch_ownership_rebuilt_after_core_change_and_ties():
    empty = (np.array([], str), np.array([], int), np.array([]), .55)
    pools = [(['A', 'B', 'B'], [0, 0, 1], [.8, .9, .9], .65),
             (['A', 'C'], [1, 1], [.99, .8], .55),
             (['D', 'D'], [0, 1], [.96, .96], .95),
             (['B', 'C'], [1, 0], [.8, .99], .55)]
    result = decode(pools)
    assert result['selected_ids'].tolist() == ['A', 'C', 'D', 'B']
    assert result['selected_group'].tolist() == [0, 1, 0, 1]
    # Exact core tie rejects B there, rescue ties retain first, earlier branch owns C.
    assert result['selected_branch'].tolist() == [0, 1, 2, 3]
