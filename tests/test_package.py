"""Package-level release identity tests."""

import proctab


def test_public_version_matches_alpha_release():
    assert proctab.__version__ == "0.1.0a1"
