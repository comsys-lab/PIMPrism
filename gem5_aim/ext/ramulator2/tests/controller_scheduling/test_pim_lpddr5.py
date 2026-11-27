import pytest

from tests.controller_scheduling.pim_cases import CASES

pytestmark = pytest.mark.controller_scheduling


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.__name__)
def test_pim_lpddr5(case):
    """gem5 PIM sequencer on LPDDR5_PIM."""
    case("LPDDR5")
