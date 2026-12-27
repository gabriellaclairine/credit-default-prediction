import numpy as np
import pandas as pd
import pytest

from src.drift import make_reference, report

RNG = np.random.default_rng(0)


def frame(n=5000, shift=0.0):
    return pd.DataFrame({"income": RNG.normal(100 + shift, 10, n), "job": RNG.choice(["a", "b"], n)})


@pytest.fixture(scope="module")
def ref():
    return make_reference(frame())


def status(batch, ref):
    return report(batch, ref).set_index("field").status


def test_same_distribution_is_stable(ref):
    assert (status(frame(), ref) == "stable").all()


def test_shifted_numbers_raise_an_alert_only_for_that_field(ref):
    s = status(frame(shift=15), ref)
    assert s["income"] == "alert" and s["job"] == "stable"


def test_field_that_stops_arriving_is_an_alert(ref):
    assert status(frame().assign(income=np.nan), ref)["income"] == "alert"


def test_unseen_category_is_an_alert(ref):
    assert status(frame().assign(job="new"), ref)["job"] == "alert"
