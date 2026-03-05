import pytest
import numpy as np
from src.processing import XRDProcessor


@pytest.fixture
def synthetic_data():
    x = np.linspace(10, 80, 500)
    peak = 100 * np.exp(-((x - 38)**2) / 2)
    noise = np.random.normal(0, 2, x.shape)
    return x, peak + noise


def test_cleaning_reduces_noise(synthetic_data):
    x, y_noisy = synthetic_data
    proc = XRDProcessor(x, y_noisy)

    original_variance = np.var(y_noisy)
    cleaned_y = proc.clean_data()
    cleaned_variance = np.var(cleaned_y)

    assert cleaned_variance < original_variance


def test_peak_detection_accuracy(synthetic_data):
    x, y_noisy = synthetic_data
    proc = XRDProcessor(x, y_noisy)
    proc.clean_data()

    peak_angles, _ = proc.find_structure_peaks(height=50)

    assert any(np.isclose(peak_angles, 38.0, atol=1.0))


def test_empty_signal_returns_no_peaks():
    x = np.linspace(10, 20, 100)
    y = np.zeros(100)
    proc = XRDProcessor(x, y)

    peaks, _ = proc.find_structure_peaks(height=10)
    assert len(peaks) == 0
