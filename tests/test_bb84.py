"""Sanity tests: the protocol must reproduce textbook values on an ideal simulator."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from bb84 import bb84_circuit, get_backend, run_config  # noqa: E402


def sifted_qber(rows):
    sift = [r for r in rows if r["alice_basis"] == r["bob_basis"]]
    return np.mean([r["alice_bit"] != r["bob_bit"] for r in sift]), len(sift)


@pytest.fixture(scope="module")
def ideal():
    backend, _ = get_backend("ideal")
    return backend


def test_circuit_shape():
    n = 5
    z = np.zeros(n, dtype=int)
    qc = bb84_circuit(z, z, z, np.zeros(n, dtype=bool), z)
    assert qc.num_qubits == n
    assert qc.num_clbits == n                       # no Eve register without Eve


def test_circuit_with_eve_has_extra_register():
    n = 5
    z = np.zeros(n, dtype=int)
    qc = bb84_circuit(z, z, z, np.ones(n, dtype=bool), z)
    assert qc.num_clbits == 2 * n


def test_no_eve_gives_zero_qber(ideal):
    rng = np.random.default_rng(0)
    rows = run_config(ideal, "ideal", n_qubits=10, n_circuits=20, eve_frac=0.0, delay_us=0.0, rng=rng)
    q, n = sifted_qber(rows)
    assert n > 50
    assert q == 0.0


def test_full_intercept_resend_gives_25_percent(ideal):
    rng = np.random.default_rng(1)
    rows = run_config(ideal, "ideal", n_qubits=10, n_circuits=60, eve_frac=1.0, delay_us=0.0, rng=rng)
    q, n = sifted_qber(rows)
    se = np.sqrt(0.25 * 0.75 / n)
    assert abs(q - 0.25) < 4 * se                   # within 4 sigma of theory


def test_sifting_keeps_about_half(ideal):
    rng = np.random.default_rng(2)
    rows = run_config(ideal, "ideal", n_qubits=10, n_circuits=40, eve_frac=0.0, delay_us=0.0, rng=rng)
    _, n = sifted_qber(rows)
    total = len(rows)
    assert abs(n / total - 0.5) < 0.1
