"""Images the review pages carry inside themselves."""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

from csnav.data.ground_truth.labels import PanopticClass
from csnav.viz.window_imagery import CLASS_TINTS, jpeg_data_uri, tint_classes


def test_a_data_uri_is_the_image_made_smaller():
    image = np.zeros((40, 80, 3), np.uint8)
    image[:, 40:] = 250
    head, body = jpeg_data_uri(image, max_px=20).split(",")
    back = np.asarray(Image.open(io.BytesIO(base64.b64decode(body))))
    assert head == "data:image/jpeg;base64" and back.shape == (10, 20, 3)
    assert back[:, :6].max() < 30 and back[:, 14:].min() > 220


def test_tints_cover_their_class_and_nothing_else():
    image = np.full((1, 3, 3), 100, np.uint8)
    semantic = np.array([[0, int(PanopticClass.ROAD), int(PanopticClass.INTERSECTION)]])
    out = tint_classes(image, semantic, 0.25)
    assert out.dtype == np.uint8 and (image == 100).all()
    for got, cls in zip(out[0], (None, PanopticClass.ROAD, PanopticClass.INTERSECTION), strict=True):
        np.testing.assert_array_equal(got, [100] * 3 if cls is None else [int(75 + 0.25 * c) for c in CLASS_TINTS[cls]])
