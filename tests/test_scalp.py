"""Scalp (CHB-MIT) pipeline, on synthetic recordings so no download is needed."""

import numpy as np
import pytest

from seizure import analyze
from seizure.__main__ import main as cli
from seizure.edf import Channel, read_edf, write_edf
from seizure.scalp import (
    CHANNELS,
    ScalpDetector,
    bipolar,
    file_features,
    labels_per_second,
    leave_patients_out,
    load_cache,
    parse_summary,
    patient,
    summarise,
)

SUMMARY = """Data Sampling Rate: 256 Hz

File Name: chb99_01.edf
File Start Time: 11:42:54
Number of Seizures in File: 0

File Name: chb99_02.edf
Number of Seizures in File: 2
Seizure 1 Start Time: 10 seconds
Seizure 1 End Time: 25 seconds
Seizure 2 Start Time: 100 seconds
Seizure 2 End Time: 130 seconds

File Name: chb99_03.edf
Seizure Start Time: 5 seconds
Seizure End Time: 9 seconds
"""


def test_parse_summary_handles_both_formats():
    assert parse_summary(SUMMARY) == {
        "chb99_01.edf": [],
        "chb99_02.edf": [(10, 25), (100, 130)],
        "chb99_03.edf": [(5, 9)],
    }


def test_labels_and_patients():
    assert labels_per_second(8, [(2, 4), (6, 20)]).tolist() == [0, 0, 1, 1, 0, 0, 1, 1]
    assert patient("chb21") == "chb01" and patient("chb05") == "chb05"


def synthetic_recording(seconds=240, seizure=(100, 160), rate=256, seed=0, referential=False):
    """18-channel EEG: background noise, and a large 3 Hz rhythm during the seizure."""
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * rate) / rate
    burst = np.zeros_like(t)
    a, b = seizure
    burst[a * rate : b * rate] = 1
    channels = []
    if referential:  # electrodes against a common reference, as in a few CHB-MIT files
        electrodes = sorted({e for name in CHANNELS for e in name.split("-")})
        for e in electrodes:
            x = rng.normal(0, 20, len(t)) + burst * 150 * np.sin(2 * np.pi * 3 * t + rng.uniform(0, 6))
            channels.append(Channel(f"{e}-CS2", rate, "uV", x))
        return channels
    for name in CHANNELS:
        x = rng.normal(0, 20, len(t)) + burst * 150 * np.sin(2 * np.pi * 3 * t)
        channels.append(Channel(name, rate, "uV", x))
    return channels


def test_bipolar_channels_derived_from_referential_montage():
    channels = synthetic_recording(seconds=4, referential=True)
    derived = bipolar(channels, "F7-T7")
    by = {c.label: c for c in channels}
    assert np.allclose(derived.samples, by["F7-CS2"].samples - by["T7-CS2"].samples)
    assert all(bipolar(channels, name) is not None for name in CHANNELS)
    assert bipolar(channels[:3], "CZ-PZ") is None


def fast_detector():
    # Class weighting makes this scikit-learn's binning very slow on tiny data.
    return ScalpDetector(negatives_per_file=100, max_iter=40, class_weight=None)


@pytest.fixture(scope="module")
def recordings(tmp_path_factory):
    folder = tmp_path_factory.mktemp("chb")
    files = []
    for i in range(4):
        path = folder / f"rec{i}.edf"
        write_edf(path, synthetic_recording(seed=i))
        features, labels = file_features(path, [(100, 160)])
        files.append((f"chb0{i + 1}", path.name, features, labels))
    return folder, files


def test_file_features_shape(recordings):
    _, files = recordings
    _, _, features, labels = files[0]
    assert features.shape == (240, 18, 20) and labels.sum() == 60


def test_detector_finds_seizure_in_held_out_patients(recordings):
    _, files = recordings
    scored = leave_patients_out(
        files,
        lambda: ScalpDetector(negatives_per_file=100, max_iter=40, class_weight=None),
        n_splits=2,
        log=lambda _: None,
    )
    assert len(scored) == 4
    m = summarise(scored, threshold=0.7, smoothing=9)
    assert m["seizures"] == 4 and m["detected"] == 1.0
    assert m["false_alarms_per_hour"] < 30 and m["specificity"] > 0.9


def test_analyze_edf_with_scalp_model(recordings, tmp_path):
    folder, files = recordings
    detector = ScalpDetector(negatives_per_file=100, max_iter=40, class_weight=None).fit(
        [(f, y) for _, _, f, y in files[1:]]
    )
    a = analyze(detector, folder / "rec0.edf", smoothing=9, threshold=0.7, channel="T7-P7")
    assert a.channels_used == 18 and a.channel == "T7-P7" and a.seconds == 240
    assert len(a.episodes) == 1 and abs(a.episodes[0].start - 100) <= 5

    few = tmp_path / "few.edf"
    write_edf(few, synthetic_recording(seconds=10)[:3])
    with pytest.raises(ValueError, match="only 3 of its 18 channels"):
        analyze(detector, few)
    with pytest.raises(ValueError, match="needs a multichannel EDF"):
        analyze(detector, "Input/Continuous_example.csv")


def test_cli_scalp_without_data(capsys, tmp_path):
    assert cli(["scalp", "evaluate", "--data", str(tmp_path)]) == 1
    assert "scalp download" in capsys.readouterr().err
    assert load_cache(tmp_path) == []


def test_read_written_recording(recordings):
    folder, _ = recordings
    channels = read_edf(folder / "rec0.edf")
    assert [c.label for c in channels] == CHANNELS


def test_cli_scalp_model_on_example(capsys):
    assert cli(["predict", "Input/Scalp_example.edf", "--model", "scalp"]) == 0
    out = capsys.readouterr().out
    assert "18 channels combined; chart shows FP1-F7 at 256 Hz" in out
    # The marked seizure is at 2:30-4:00; the shipped model never saw this patient.
    assert "seizure activity 2:" in out
    assert cli(["monitor", "--model", "scalp", "--source", "Input/Continuous_example.csv"]) == 1
    assert "multichannel" in capsys.readouterr().err


def test_example_patient_left_out_of_training():
    from seizure.scalp import EXAMPLE, EXAMPLE_PATIENTS

    assert patient(EXAMPLE[0]) in EXAMPLE_PATIENTS
