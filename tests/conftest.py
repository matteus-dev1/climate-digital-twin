import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from climate_twin.data import carregar_serie  # noqa: E402
from climate_twin.ml.pipeline import treinar  # noqa: E402


@pytest.fixture(scope="session")
def pacote():
    """Pipeline completo sobre os dados do repositório (treina uma vez por sessão)."""
    return treinar()


@pytest.fixture(scope="session")
def serie():
    return carregar_serie()
