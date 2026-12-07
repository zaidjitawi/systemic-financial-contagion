import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from systemic_risk.balance_sheets.synthetic import demo_six_bank  # noqa: E402
from systemic_risk.config import PROCESSED_DIR  # noqa: E402


@pytest.fixture
def demo():
    return demo_six_bank()


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


HAS_OSFI = (PROCESSED_DIR / "osfi_balance_sheet_monthly.parquet").exists()
HAS_MARKET = (PROCESSED_DIR / "market_macro_raw_frequency.parquet").exists()
needs_data = pytest.mark.skipif(not (HAS_OSFI and HAS_MARKET), reason="processed empirical data not available")
