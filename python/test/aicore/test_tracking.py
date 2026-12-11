# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Model-free installed-wheel tracking lifecycle and state isolation."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest


@pytest.mark.parametrize(
    "kind",
    ["bytetrack", "botsort", "ocsort", "deepocsort", "fasttrack", "tracktrack"])
def test_state_isolation_and_owned_result(ai, kind):
    config = ai.TrackingConfig(kind)
    detections = np.array([[40, 40, 20, 20, -10, .95, 3, 0]], dtype=np.float64)
    with ai.TrackingSession(config) as a, ai.TrackingSession(config) as b:

        def update(session):
            result = session.update(detections, source_id=123, generation=456)
            for _ in range(5):
                session.update(detections)
            return result

        with ThreadPoolExecutor(2) as pool:
            first, second = list(pool.map(update, (a, b)))
        assert first.boxes.shape == (1, 9)
        assert first.boxes[0, 8] == second.boxes[0, 8] == 1
        assert first.source_id == 123 and first.generation == 456
        a.cancel()
        with pytest.raises(RuntimeError, match="cancelled"):
            a.update(detections)
        a.reset()
        assert a.update(detections).boxes[0, 8] == 1
        assert a.update(np.empty((0, 8))).boxes.shape == (0, 9)
    assert first.boxes[0, 8] == 1
    with pytest.raises(RuntimeError, match="closed"):
        a.update(detections)


def test_input_changes_require_reset(ai):
    config = ai.TrackingConfig("botsort")
    config.with_reid = True
    rows = np.array([[40, 40, 20, 20, -10, .95, 3, 0]], dtype=float)
    # Padded rows are borrowed using the real stride, not a tight-row guess.
    image = np.zeros((64, 100, 3), np.uint8)[:, :80]
    with ai.TrackingSession(config) as session:
        session.update(rows, image=image, embeddings=np.ones((1, 4)))
        with pytest.raises(RuntimeError, match="embedding dimension changed"):
            session.update(rows, embeddings=np.ones((1, 2)))
        with pytest.raises(RuntimeError, match="image dimensions changed"):
            session.update(rows, image=np.zeros((60, 80, 3), np.uint8))
        session.reset()
        assert session.update(rows, embeddings=np.ones((1, 2))).boxes[0, 8] == 1
        bad = rows.copy()
        bad[0, 3] = 0
        with pytest.raises(RuntimeError, match="geometry"):
            session.update(bad)
