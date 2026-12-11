import pytest

from fplagent.data.synthetic import simulate
from fplagent.features import build_features


@pytest.fixture(scope="session")
def matches():
    return simulate(n_seasons=2, n_gws=14, n_teams=10, seed=11)


@pytest.fixture(scope="session")
def features(matches):
    return build_features(matches)
