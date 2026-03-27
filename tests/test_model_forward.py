import numpy as np

from src.models import LinearCoxModel


def test_linear_model_forward_shape():
    model = LinearCoxModel(n_features=4, seed=1)
    x = np.ones((5, 4))
    risk = model.forward(x)
    assert risk.shape == (5,)
