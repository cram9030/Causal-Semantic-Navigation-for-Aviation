"""A labeling project on the real San Jose window, for each test that asks for one."""

from __future__ import annotations

import pytest

from csnav.occlusion_labels.project import LabelingProject
from tests.occlusion_labels.san_jose import write_project


@pytest.fixture()
def project(tmp_path) -> LabelingProject:
    return LabelingProject.load(write_project(tmp_path))
