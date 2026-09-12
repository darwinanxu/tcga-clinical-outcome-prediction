from pathlib import Path
import numpy as np
from src.plotting import save_kaplan_meier_plot

def test_km_plot(tmp_path: Path):
    out = save_kaplan_meier_plot(np.array([1, 2, 3, 4]), np.array([1, 0, 1, 1]), np.array([-.2, .1, .5, .8]), tmp_path / "km.png")
    assert out.exists()
