"""Box-1 blocks whose photodiode is missing for part of the block (the `SyncPatch` rejects
them): photodiode times where the diode is present, vsync + the block's measured latency
elsewhere (`npc_stim.display_times._estimate_partial_photodiode_block`; 699847_2024-04-18,
706401_2024-04-22/23/24). Synthetic sync + stim files."""

from __future__ import annotations

import pathlib

import h5py
import npc_sync
import numpy as np
import pytest

import npc_stim
import npc_stim.display_times as dt

FS = 100_000
LABELS = [""] * 32
LABELS[2], LABELS[4], LABELS[5] = "vsync_stim", "stim_photodiode", "stim_running"
R = 1 / 60
LAT_R, LAT_F = 0.020, 0.024
N_FRAMES = 16_000

pytestmark = pytest.mark.skipif(
    not hasattr(npc_sync, "align_diode_toggles"),
    reason="npc_sync without box-1 diode alignment",
)


def _files(
    tmp: pathlib.Path,
    name: str,
    present: np.ndarray,
    rising_latency: np.ndarray | None = None,
    extra_pulses: tuple[int, ...] = (),
    pulse_every: int = 900,
):
    """Box-1 block of `N_FRAMES` frames, a held frame every 300 (landmarks for the alignment).
    The diode toggles (white: rising, `rising_latency` (default `LAT_R`) after the display;
    black: falling, `LAT_F` after) only on frames where `present`; elsewhere the line stays put,
    apart from a sporadic 15 ms pulse every `pulse_every` frames (900: as in the dead stretches
    of 699847_2024-04-18). `extra_pulses`: white frames with a 5 ms black pulse half a refresh after
    their toggle (neither a toggle, phantom flicker nor a glitch)."""
    n = N_FRAMES
    lat_r = np.full(n, LAT_R) if rising_latency is None else rising_latency
    n_ref = np.ones(n - 1, int)
    n_ref[150::300] = 2
    n_ref[300::600] = 3
    display = 5.0 + np.r_[0, np.cumsum(n_ref)] * R
    rng = np.random.default_rng(2)
    fall = display + 0.0002 + rng.normal(0, 2e-5, n)
    fi = np.diff(fall)
    edges = []
    for t in fall:
        edges += [(t - 0.015, 2, 1), (t, 2, 0)]
    line = 0
    for k in range(n):
        white = int(k % 2 == 0)
        if present[k]:
            if line != white:
                edges.append((display[k] + (lat_r[k] if white else LAT_F), 4, white))
                line = white
        elif (
            k % pulse_every == pulse_every // 2
            and line == 0
            and not present[k - 10 : k + 10].any()
        ):
            edges += [(display[k] + 0.030, 4, 1), (display[k] + 0.045, 4, 0)]
        if k in extra_pulses:
            assert present[k] and white
            t = display[k] + lat_r[k] + R / 2
            edges += [(t, 4, 0), (t + 0.005, 4, 1)]
    edges += [(4.95, 5, 1), (fall[-1] + 0.05, 5, 0)]
    items = sorted((int(round(t * FS)), b, v) for t, b, v in edges)
    times, states, state = [0], [0], 0
    for s, b, v in items:
        state = (state | (1 << b)) if v else (state & ~(1 << b))
        if times[-1] == s:
            states[-1] = state
        else:
            times.append(s)
            states.append(state)
    total_sec = int(fall[-1]) + 10
    sync = tmp / f"{name}.h5"
    meta = {
        "ni_daq": {"sample_freq": float(FS), "counter_bits": 32, "event_bits": 32},
        "start_time": "2026-01-01 10:00:00.000000",
        "stop_time": f"2026-01-01 10:{total_sec // 60:02d}:{total_sec % 60:02d}.000000",
        "line_labels": LABELS,
        "timeouts": [],
        "version": "synthetic",
        "total_samples": total_sec * FS,
    }
    with h5py.File(sync, "w") as f:
        f["data"] = np.c_[np.asarray(times, np.uint32), np.asarray(states, np.uint32)]
        f["meta"] = str(meta)
    stim = tmp / f"DynamicRouting1_000000_20260101_100004_{name}.hdf5"
    with h5py.File(stim, "w") as f:
        f["frameIntervals"] = fi
        f["startTime"] = b"20260101_100004"
        f["diodeBoxFrameInterval"] = 1
    return sync, stim, fi, display


def _block(sync: pathlib.Path, stim: pathlib.Path, fi: np.ndarray):
    """The block with a SyncPatch, which must have rejected its diode edges."""
    raw = npc_sync.SyncDataset(sync)
    patch = npc_sync.build_sync_patch(
        raw, [npc_sync.StimBlock(0, fi, 1, "synthetic")], builder="test"
    )
    (record,) = patch.diode_blocks
    assert record.status == "rejected", record
    (block,) = npc_stim.get_display_times(
        npc_sync.SyncDataset(sync, patch=patch), [stim], fallback="constant_lag"
    )
    return block


@pytest.mark.parametrize("missing", ("start", "end"))
def test_diode_missing_for_part_of_block_is_used_where_present(
    tmp_path, missing
) -> None:
    """Diode absent for the first 6,000 frames (699847_2024-04-18, 706401_2024-04-24) or after
    frame 10,000 (706401_2024-04-22/23): the covered frames get the photodiode times of the same
    block with the diode present throughout, the others vsync + the measured latency."""
    covered = np.zeros(N_FRAMES, bool)
    if missing == "start":
        covered[6000:] = True
    else:
        covered[:10000] = True
    sync, stim, fi, display = _files(tmp_path, missing, covered)
    block = _block(sync, stim, fi)
    assert block.source == "photodiode", block.reason
    assert block.frame_source is not None
    assert np.array_equal(block.frame_source == 2, ~covered)
    assert "without photodiode coverage" in block.notes
    assert "SyncPatch rejected" in block.notes

    # the covered frames are as in the block with the diode present throughout
    full_sync, full_stim, *_ = _files(tmp_path, "full", np.ones(N_FRAMES, bool))
    (full,) = npc_stim.get_display_times(npc_sync.SyncDataset(full_sync), [full_stim])
    assert full.source == "photodiode" and full.frame_source is None
    assert np.allclose(
        block.display_times[covered], full.display_times[covered], atol=2e-5
    )
    on = np.flatnonzero(covered & (np.arange(N_FRAMES) % 2 == 0))
    expected = display[on] + LAT_R + dt.MONITOR_CENTER_REFRESH_TIME
    assert np.max(np.abs(block.display_times[on] - expected)) < 2e-5

    # the uncovered frames: vsync + the median latency of the measured frames, not the
    # generic constant lag
    latency = block.display_times - block.vsync_times
    measured_latency = np.median(latency[covered])
    assert np.allclose(latency[~covered], measured_latency)
    assert abs(measured_latency - dt.CONSTANT_MONITOR_LAG) > 1e-4
    assert np.all(np.diff(block.display_times) > 0)


def test_scattered_dropouts_are_still_rejected(tmp_path) -> None:
    """Toggles missing every ~200 frames after a covered stretch (699847_2024-04-17
    Spontaneous): the diode drops out, it isn't missing, so no photodiode times."""
    present = np.ones(N_FRAMES, bool)
    for k in range(4000, N_FRAMES, 200):
        present[k : k + 2] = False
    sync, stim, fi, _ = _files(tmp_path, "dropouts", present)
    block = _block(sync, stim, fi)
    assert block.source == "constant_lag"
    assert "drops out" in block.reason and "SyncPatch rejected" in block.reason


def test_noisy_missing_stretch_is_still_rejected(tmp_path) -> None:
    """A pulse every 20 frames (10% edges per frame, more than
    `PARTIAL_DIODE_MAX_CORE_EDGE_FRACTION`) where the diode has no toggles: the line isn't
    quiet there, so no photodiode times."""
    present = np.zeros(N_FRAMES, bool)
    present[:6000] = True
    sync, stim, fi, _ = _files(tmp_path, "noisy", present, pulse_every=20)
    block = _block(sync, stim, fi)
    assert block.source == "constant_lag"
    assert "drops out" in block.reason


def test_more_than_two_uncovered_stretches_are_still_rejected(tmp_path) -> None:
    """The diode missing in 3 separate stretches (more than
    `PARTIAL_DIODE_MAX_UNCOVERED_STRETCHES`): it drops out, so no photodiode times."""
    present = np.ones(N_FRAMES, bool)
    for a, z in ((0, 1000), (5000, 5500), (10000, 10500)):
        present[a:z] = False
    sync, stim, fi, _ = _files(tmp_path, "three", present)
    block = _block(sync, stim, fi)
    assert block.source == "constant_lag"
    assert "3 separate stretches without photodiode coverage" in block.reason


def test_inconsistent_diode_where_present_is_still_rejected(tmp_path) -> None:
    """An unexplained diode pulse in the covered stretch: the diode is inconsistent where it
    is present, so no photodiode times."""
    present = np.zeros(N_FRAMES, bool)
    present[6000:] = True
    sync, stim, fi, _ = _files(tmp_path, "pulse", present, extra_pulses=(9000,))
    block = _block(sync, stim, fi)
    assert block.source == "constant_lag"
    assert "inconsistent where it is present" in block.reason


def test_too_little_coverage_is_still_rejected(tmp_path) -> None:
    """A covered stretch shorter than `PARTIAL_DIODE_MIN_RUN_FRAMES`: no photodiode times."""
    present = np.zeros(N_FRAMES, bool)
    present[N_FRAMES - dt.PARTIAL_DIODE_MIN_RUN_FRAMES + 100 :] = True
    sync, stim, fi, _ = _files(tmp_path, "short", present)
    block = _block(sync, stim, fi)
    assert block.source == "constant_lag"
    assert "no stretch of" in block.reason


@pytest.mark.parametrize("where", ("end", "middle"))
def test_drifting_diode_latency_is_trimmed(tmp_path, where) -> None:
    """The white (rising) toggles come later and later after the vsync (706401_2024-04-22/23:
    20 -> 34 ms before the diode is lost; also with resets in the middle of a stretch):
    frames where the running median of the rising-toggle latency is more than
    `PARTIAL_DIODE_MAX_DRIFT_SEC` from the stretch's baseline lose their photodiode times and
    get vsync + the latency measured on the other covered frames. Without the trim, the
    residual step check rejected the whole block."""
    present = np.zeros(N_FRAMES, bool)
    lat_r = np.full(N_FRAMES, LAT_R)
    if where == "end":
        # diode lost after frame 10,000, drifting 20 -> 30 ms over its last 2,000 frames
        present[:10000] = True
        lat_r[8000:10000] = np.linspace(LAT_R, 0.030, 2000)
        drift_starts = 8000 + 0.3 * 2000  # where it reaches baseline + 3 ms
    else:
        # diode lost after frame 14,000; 20 -> 30 -> 20 ms over frames 6,000-8,000
        present[:14000] = True
        lat_r[6000:7000] = np.linspace(LAT_R, 0.030, 1000)
        lat_r[7000:8000] = np.linspace(0.030, LAT_R, 1000)
    sync, stim, fi, display = _files(tmp_path, where, present, rising_latency=lat_r)
    block = _block(sync, stim, fi)
    assert block.source == "photodiode", block.reason
    assert "not used: the rising-toggle latency drifts" in block.notes
    photodiode = block.frame_source != 2
    on = np.arange(N_FRAMES) % 2 == 0
    if where == "end":
        # (to within a toggle pair: vsync jitter)
        assert np.flatnonzero(photodiode)[0] == 0
        assert abs(np.flatnonzero(photodiode)[-1] + 1 - drift_starts) <= 4
    else:
        steps = np.flatnonzero(np.diff(np.r_[0, photodiode.astype(int), 0]))
        runs = list(zip(steps[::2], steps[1::2]))
        assert len(runs) == 2, runs
        # the running median of each side of the triangle (monotonic over the window) passes
        # baseline + 3 ms 300 frames from its start
        assert runs[0][0] == 0 and abs(runs[0][1] - 6300) <= 4, runs
        assert abs(runs[1][0] - 7700) <= 4 and runs[1][1] == 14000, runs
    # photodiode frames are where the diode put them; all within 3 ms of the baseline (+ jitter)
    measured = photodiode & on
    expected = display + lat_r + dt.MONITOR_CENTER_REFRESH_TIME
    assert np.max(np.abs(block.display_times[measured] - expected[measured])) < 2e-5
    assert np.all(lat_r[measured] - LAT_R <= dt.PARTIAL_DIODE_MAX_DRIFT_SEC + 1e-4)
    # the other frames get vsync + the latency of the photodiode frames
    latency = block.display_times - block.vsync_times
    assert np.allclose(latency[~photodiode], np.median(latency[photodiode]))
    assert abs(np.median(latency[photodiode]) - (np.median(latency[measured]))) < 1e-4
    assert np.all(np.diff(block.display_times) > 0)


def test_drift_baseline_is_the_blocks(tmp_path) -> None:
    """A covered stretch that starts after a partial reset of the drift (706401_2024-04-22:
    rising toggles 25 - 28 ms after 28 min, against 20 ms at the start of the block) is
    judged against the block's baseline, not its own: none of it keeps photodiode times."""
    present = np.zeros(N_FRAMES, bool)
    present[:6000] = True
    present[6500:12000] = True
    lat_r = np.full(N_FRAMES, LAT_R)
    lat_r[6500:12000] = LAT_R + 0.005
    sync, stim, fi, _ = _files(tmp_path, "second", present, rising_latency=lat_r)
    block = _block(sync, stim, fi)
    assert block.source == "photodiode", block.reason
    photodiode = block.frame_source != 2
    assert np.array_equal(np.flatnonzero(photodiode)[[0, -1]], [0, 5999])
    assert "6500-11999 not used: the rising-toggle latency drifts" in block.notes


def test_vsyncs_not_matching_stim_file_keep_constant_lag(tmp_path) -> None:
    """The partial photodiode needs vsyncs good enough to time the frames without it
    (`get_partial_diode_vsync_problem`): a dropped refresh in the vsyncs 2 frames away from
    the stim file's fails the frame index check, so the block keeps vsync + constant lag."""
    present = np.zeros(N_FRAMES, bool)
    present[6000:] = True
    sync, stim, fi, _ = _files(tmp_path, "gate", present)
    stim_fi = fi.copy()
    stim_fi[[150, 152]] = stim_fi[[152, 150]]
    with h5py.File(stim, "r+") as f:
        f["frameIntervals"][:] = stim_fi
    block = _block(sync, stim, fi)
    assert block.source == "constant_lag"
    assert "vsyncs not good enough to time frames without the photodiode" in block.reason
    assert "don't match the stim file's frameIntervals" in block.reason
    assert np.allclose(
        block.display_times - block.vsync_times, dt.CONSTANT_MONITOR_LAG
    )
