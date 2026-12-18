import numpy as np
from data import generate, render, step, SPLITS, dataset


def test_episodes():
    images, actions, states = generate()
    assert images.shape == (2000, 21, 32, 32, 3) and images.dtype == np.uint8
    assert actions.shape == (2000, 20) and actions.dtype == np.int64
    assert states.shape == (2000, 21, 4) and states.dtype == np.float32
    assert np.all((states[..., :2] >= 2) & (states[..., :2] <= 29))
    assert np.allclose(step(states[:, :-1], actions), states[:, 1:])
    for t in range(21):
        assert np.array_equal(render(states[:, t]), images[:, t])
    assert np.array_equal(generate()[2], states)
    assert len(np.unique(states[:, 0], axis=0)) == 2000
    ids = np.arange(2000)
    assert np.array_equal(np.concatenate([ids[s] for s in SPLITS]), ids)
    assert [len(dataset(images, actions, s)) for s in SPLITS] == [1600, 200, 200]
    print(np.bincount(actions.ravel()))
    assert np.all(abs(np.bincount(actions.ravel()) - 8000) < 400)


def test_collision_and_inertia():
    assert np.allclose(step(np.array([29, 10, 1, 1]), 0), [29, 10.7, 0, 0.7])
    assert np.allclose(step(np.array([9, 9, 0, 0]), 1), [9, 8, 0, -1])
