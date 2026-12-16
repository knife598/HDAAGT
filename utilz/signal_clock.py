"""Green phase age from observations available at or before the forecast frame."""
import numpy as np
import torch
from torch.utils.data import Dataset


def green_phase_ages(frames, phases):
    """Return each lamp's elapsed green frames, with -1 for unknown or non-green."""
    adjacent = np.r_[False, np.diff(frames) == 1][:, None]
    green = phases == 0
    previous_red = np.concatenate((np.zeros_like(green[:1]), phases[:-1] > 0), axis=0)
    frame_index = np.arange(len(frames))[:, None]
    start = np.maximum.accumulate(np.where(green & adjacent & previous_red, frame_index, -1), axis=0)
    reset = np.maximum.accumulate(np.where(~green | ~adjacent, frame_index, -1), axis=0)
    return np.where(start > reset, frame_index - start, -1)


def earliest_green_offsets(frames, phases, margin_frames):
    """Estimate red wait from three completed, uninterrupted green-to-green cycles."""
    result = np.full(phases.shape, -1, dtype=np.int64)
    consecutive = np.diff(frames) == 1
    for light, phase in enumerate(phases.T):
        transitions = np.flatnonzero(consecutive & (phase[:-1] > 0) & (phase[1:] == 0)) + 1
        for index in range(3, len(transitions)):
            starts = transitions[index - 3:index + 1]
            current = starts[-1]
            if frames[current] - frames[starts[0]] != current - starts[0]:
                continue
            periods = np.diff(frames[starts])
            if periods.max() > periods.min() * 1.05:
                continue
            stop = transitions[index + 1] if index + 1 < len(transitions) else len(frames)
            rows = np.arange(current, stop)
            elapsed = frames[rows] - frames[current]
            remaining = periods.min() - elapsed - margin_frames
            known = (phase[rows] > 0) & (elapsed == rows - current) & (remaining > 0)
            result[rows[known], light] = remaining[known]
    return result


class SignalClockDataset(Dataset):
    def __init__(self, dataset, observed_table, history_steps, red_margin_frames=None):
        self.dataset = dataset
        phases = observed_table[['Frame', 'Tr3', 'Tr4']].drop_duplicates()
        if phases['Frame'].duplicated().any():
            raise ValueError('observations in the same frame must agree on both signal phases')
        phases = phases.set_index('Frame').sort_index()
        frames = phases.index.to_numpy()
        ages = green_phase_ages(frames, phases.to_numpy())
        anchors = np.array([frames_in_window[history_steps - 1] for frames_in_window in dataset.Fr])
        positions = np.searchsorted(frames, anchors)
        found = (positions < len(frames)) & (frames[positions.clip(max=len(frames) - 1)] == anchors)
        self.green_phase_age_steps = self._at_anchors(ages, positions, found)
        self.red_release_offset_frames = None
        if red_margin_frames is not None:
            offsets = earliest_green_offsets(frames, phases.to_numpy(), red_margin_frames)
            self.red_release_offset_frames = self._at_anchors(offsets, positions, found)

    @staticmethod
    def _at_anchors(observations, positions, found):
        values = np.full((len(positions), 2), -1, dtype=np.int64)
        values[found] = observations[positions[found]]
        return torch.from_numpy(values)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = (*self.dataset[index], self.green_phase_age_steps[index])
        if self.red_release_offset_frames is not None:
            item = (*item, self.red_release_offset_frames[index])
        return item
