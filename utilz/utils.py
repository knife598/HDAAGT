"""Scene data pipeline for continuous meter coordinates and explicit masks."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from utilz.config import categorical_fields
from utilz.csv_input import csv_columns, feature_columns, load_csv_table, loadcsv, validate_countdown_inputs
from utilz.features import build_features, distance_adjacency, select_history_agents
from utilz.layout import validate as validate_layout


CACHE_VERSION = 'continuous-meters-v1'


def data_split_seed(config):
    return int(config.get('split_seed', config.get('seed', 42)))


def cache_signature(config):
    keys = ('Columns_to_keep', 'Nnodes', 'sl', 'future', 'dwn_smple', 'sw', 'sn',
            'frame_rate_hz', 'coordinate_origin_m', 'coordinate_scale_m',
            'adjacency_scale_m', 'use_kinematics', 'use_road_state',
            'train_ratio', 'val_ratio', 'input_size', 'stop_speed_mps',
            'near_radius_m', 'zone_speed_scale_mps', 'age_scale_s',
            'zone_count_scale', 'near_count_scale')
    signature = {'version': CACHE_VERSION, 'data_path': str(config['detection_path']),
                 'seed': data_split_seed(config),
                 **{key: config.get(key) for key in keys}}
    path = Path(config['detection_path'])
    if path.is_file():
        signature['data_size'] = path.stat().st_size
        signature['data_mtime_ns'] = path.stat().st_mtime_ns
    signature['recording_ranges'] = recording_ranges(config)
    if 'agent_type_vocab_size' in config:
        signature['agent_type_vocab_size'] = config['agent_type_vocab_size']
    if config.get('lane_feature'):
        signature['lane_feature'] = True
    if config.get('split_mode', 'random_blocks') != 'random_blocks':
        signature['split_mode'] = config['split_mode']
    if 'csv_columns' in config:
        signature['csv_columns'] = csv_columns(config)
    if config.get('signal_countdown_as_state'):
        signature['signal_countdown_as_state'] = True
    if config.get('signal_phase_only'):
        signature['signal_phase_only'] = True
    return signature


def recording_ranges(config):
    """Respect recording boundaries from the merged-CSV sidecar."""
    path = Path(config['detection_path']).with_suffix('.meta.json')
    if not path.is_file():
        return []
    metadata = json.loads(path.read_text(encoding='utf-8-sig'))
    ranges = sorted((int(item['frame_start']), int(item['frame_end']))
                    for item in metadata.get('recordings', [])
                    if 'frame_start' in item and 'frame_end' in item)
    if any(end < start for start, end in ranges):
        raise ValueError('recording frame ranges must be increasing')
    if any(right[0] <= left[1] for left, right in zip(ranges, ranges[1:])):
        raise ValueError('recording frame ranges must not overlap')
    return [list(bounds) for bounds in ranges]


class Scenes(Dataset):
    def __init__(self, config):
        self.config = config
        self.Nnodes = int(config['Nnodes'])
        self.NFeatures = int(config['NFeatures'])
        self.input_size = int(config['input_size'])
        self.sl = int(config['sl'])
        self.future = int(config['future'])
        self.dwn_smple = int(config['dwn_smple'])
        self.sw = int(config['sw'])
        self.sn = int(config['sn'])
        self.xyidx = list(config['xy_indx'])
        self.device = config['device']
        if self.sl != self.future or self.sl % self.dwn_smple:
            raise ValueError('history and future must be equal and divisible by the sampling stride')
        if self.sl // self.dwn_smple < 4:
            raise ValueError('at least four sampled history steps are needed for the temporal convolutions')
        history_shape = (0, self.sl // self.dwn_smple, self.Nnodes)
        future_shape = (0, self.future // self.dwn_smple, self.Nnodes)
        self.Scene = torch.empty(*history_shape, self.input_size, dtype=torch.float32, device=self.device)
        self.Target = torch.empty(*future_shape, 2, dtype=torch.float32, device=self.device)
        self.Scene_valid = torch.empty(*history_shape, dtype=torch.bool, device=self.device)
        self.Target_valid = torch.empty(*future_shape, dtype=torch.bool, device=self.device)
        self.Adj_Mat_Scene = torch.empty(*history_shape, self.Nnodes, dtype=torch.float32, device=self.device)
        self.Fr = []
        self.ID = []
        self.block_indices = []
        self._pending = {name: [] for name in (
            'Scene', 'Target', 'Scene_valid', 'Target_valid', 'Adj_Mat_Scene')}

    def finalize(self):
        """Retain jwj's buffered construction for large, merged datasets."""
        for name, samples in self._pending.items():
            if samples:
                current = getattr(self, name)
                parts = [current, *samples] if current.size(0) else samples
                setattr(self, name, torch.cat(parts, dim=0))
                samples.clear()

    def Adjacency(self, scene, valid_mask):
        return distance_adjacency(scene, valid_mask, self.config)

    def ExtractFeatures(self, raw_scene, valid_mask):
        return build_features(raw_scene, self.config, valid_mask)

    def Slide_(self, raw_scene, valid_mask, node_ids, frames, block_index):
        # Only history-selected IDs enter the model. Future-only agents cannot
        # consume slots or reveal their presence through node selection.
        for offset in range(0, self.sn * self.sw, self.sw):
            history_slice = slice(offset, offset + self.sl)
            future_slice = slice(offset + self.sl + self.dwn_smple - 1, offset + self.sl + self.future,
                                 self.dwn_smple)
            selected = select_history_agents(valid_mask[history_slice], self.dwn_smple, self.Nnodes)
            if not selected.numel():
                continue
            raw = raw_scene[history_slice][:, selected]
            history_valid = valid_mask[history_slice][:, selected]
            features = self.ExtractFeatures(raw, history_valid)[self.dwn_smple - 1::self.dwn_smple]
            input_valid = history_valid[self.dwn_smple - 1::self.dwn_smple]
            target_xy = raw_scene[future_slice][:, selected][:, :, self.xyidx]
            target_valid = valid_mask[future_slice][:, selected]
            if not target_valid.any():
                continue
            pad = self.Nnodes - selected.numel()
            if pad:
                features = torch.cat((features, features.new_zeros(features.size(0), pad, self.input_size)), dim=1)
                target_xy = torch.cat((target_xy, target_xy.new_zeros(target_xy.size(0), pad, 2)), dim=1)
                input_valid = torch.cat((input_valid, input_valid.new_zeros(input_valid.size(0), pad)), dim=1)
                target_valid = torch.cat((target_valid, target_valid.new_zeros(target_valid.size(0), pad)), dim=1)
            validate_layout(self.config, features.size(-1))
            adjacency = self.Adjacency(features, input_valid)
            for name, value in (
                    ('Scene', features), ('Target', target_xy), ('Scene_valid', input_valid),
                    ('Target_valid', target_valid), ('Adj_Mat_Scene', adjacency)):
                self._pending[name].append(value.unsqueeze(0))
            self.Fr.append(frames[offset + self.dwn_smple - 1:offset + self.sl + self.future:self.dwn_smple])
            self.ID.append(node_ids[selected].detach().cpu())
            self.block_indices.append(int(block_index))

    def save_class(self, path, cmnt):
        self.finalize()
        folder = Path(path) / cmnt
        folder.mkdir(parents=True, exist_ok=True)
        for name in ('Scene', 'Target', 'Scene_valid', 'Target_valid', 'Adj_Mat_Scene'):
            torch.save(getattr(self, name).detach().cpu(), folder / (name + '.pt'))
        torch.save(self.Fr, folder / 'Fr.pt')
        torch.save(self.ID, folder / 'ID.pt')
        torch.save(self.block_indices, folder / 'block_indices.pt')
        (folder / 'metadata.json').write_text(
            json.dumps(cache_signature(self.config), ensure_ascii=False, indent=2), encoding='utf-8')

    def load_class(self, path, cmnt):
        folder = Path(path) / cmnt
        metadata = folder / 'metadata.json'
        if not metadata.exists() or json.loads(metadata.read_text(encoding='utf-8')) != cache_signature(self.config):
            raise ValueError('Cache is from a different data/configuration version; set generate_data=true to rebuild')
        for name in ('Scene', 'Target', 'Scene_valid', 'Target_valid', 'Adj_Mat_Scene'):
            value = torch.load(folder / (name + '.pt'), map_location=self.device, weights_only=True)
            setattr(self, name, value)
        self.Fr = torch.load(folder / 'Fr.pt', weights_only=True)
        self.ID = torch.load(folder / 'ID.pt', weights_only=True)
        self.block_indices = torch.load(folder / 'block_indices.pt', weights_only=True)

    def __len__(self):
        self.finalize()
        return self.Scene.size(0)

    def __getitem__(self, index):
        self.finalize()
        return (self.Scene[index], self.Target[index], self.Adj_Mat_Scene[index],
                self.Scene_valid[index], self.Target_valid[index])

    def mask_previously_observed_agents(self, seen):
        self.finalize()
        if not seen:
            return
        for row, ids in enumerate(self.ID):
            unseen = torch.tensor([agent not in seen for agent in ids.tolist()],
                                  dtype=torch.bool, device=self.Target_valid.device)
            self.Target_valid[row, :, :len(ids)] &= unseen
        keep = self.Target_valid.any(dim=(1, 2)).nonzero(as_tuple=True)[0]
        for name in ('Scene', 'Target', 'Scene_valid', 'Target_valid', 'Adj_Mat_Scene'):
            setattr(self, name, getattr(self, name).index_select(0, keep))
        keep_rows = keep.tolist()
        for name in ('Fr', 'ID', 'block_indices'):
            values = getattr(self, name)
            setattr(self, name, [values[row] for row in keep_rows])


def Scene_Process(Scenetr, Scenetst, Sceneval, Traffic_data, config):
    """Split disjoint raw time blocks before generating overlapping windows."""
    block_length = int(config['sl'] + config['future'] + (config['sn'] - 1) * config['sw'])
    frame_min = int(Traffic_data['Frame'].min())
    frame_max = int(Traffic_data['Frame'].max())
    ranges = recording_ranges(config) or [[frame_min, frame_max]]
    starts = [start for low, high in ranges
              for start in range(low, high - block_length + 2, block_length)]
    nblocks = len(starts)
    if nblocks < 3:
        raise ValueError('at least three complete time blocks are needed for training, validation and testing')
    train_ratio, val_ratio = float(config['train_ratio']), float(config['val_ratio'])
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 and train_ratio + val_ratio < 1):
        raise ValueError('train_ratio and val_ratio must be positive and sum to less than one')
    ntrain = max(1, min(nblocks - 2, int(train_ratio * nblocks)))
    nval = max(1, min(nblocks - ntrain - 1, int(val_ratio * nblocks)))
    chronological = config.get('split_mode') == 'chronological_disjoint'
    if chronological:
        order = range(nblocks)
    else:
        generator = torch.Generator().manual_seed(data_split_seed(config))
        order = torch.randperm(nblocks, generator=generator).tolist()
    split = {block: (0 if rank < ntrain else 2 if rank < ntrain + nval else 1)
             for rank, block in enumerate(order)}
    savelog('Time blocks: train=%d, validation=%d, test=%d'
            % (ntrain, nval, nblocks - ntrain - nval), config['ct'])

    columns = list(feature_columns(config))
    table = Traffic_data.copy()
    block_starts = np.asarray(starts, dtype=np.int64)
    frame_numbers = table['Frame'].to_numpy(dtype=np.int64)
    block_ids = np.searchsorted(block_starts, frame_numbers, side='right') - 1
    assigned_start = block_starts[np.maximum(block_ids, 0)]
    usable = (block_ids >= 0) & (frame_numbers < assigned_start + block_length)
    table['_block'] = np.where(usable, block_ids, -1)
    destinations = {0: Scenetr, 1: Scenetst, 2: Sceneval}
    for block_index, rows in table.groupby('_block', sort=True):
        block_index = int(block_index)
        if block_index < 0 or block_index >= nblocks:
            continue
        start = starts[block_index]
        ids = sorted(rows['ID'].unique().tolist())
        id_map = {value: index for index, value in enumerate(ids)}
        raw = torch.zeros(block_length, len(ids), int(config['NFeatures']),
                          dtype=torch.float32, device=config['device'])
        valid = torch.zeros(block_length, len(ids), dtype=torch.bool, device=config['device'])
        times = torch.tensor(rows['Frame'].to_numpy(dtype=np.int64) - start,
                             dtype=torch.long, device=config['device'])
        nodes = torch.tensor([id_map[value] for value in rows['ID']],
                             dtype=torch.long, device=config['device'])
        selected_values = rows[columns].to_numpy(dtype=np.float32)
        raw[times, nodes] = torch.as_tensor(selected_values, device=config['device'])
        valid[times, nodes] = True
        node_ids = torch.tensor(ids, dtype=torch.long, device=config['device'])
        frames = list(range(start, start + block_length))
        destinations[split[block_index]].Slide_(raw, valid, node_ids, frames, block_index)

    seen = set()
    for name, dataset in (('training', Scenetr), ('validation', Sceneval), ('test', Scenetst)):
        dataset.finalize()
        if chronological:
            observed = {agent for ids in dataset.ID for agent in ids.tolist()}
            dataset.mask_previously_observed_agents(seen)
            seen.update(observed)
        if not len(dataset):
            raise ValueError('%s split has no usable windows; check data length and track coverage' % name)
    return Scenetr, Scenetst, Sceneval


def validate_data(frame, config):
    selected = feature_columns(config)
    for index, size in categorical_fields(config):
        column = selected[index]
        values = frame[column].to_numpy(dtype=float)
        if not np.equal(values, np.rint(values)).all() or (values < 0).any() or (values >= int(size)).any():
            raise ValueError('%s must contain category indices from 0 to %d' % (column, int(size) - 1))
    if 'signal_by_zone' in config:
        validate_countdown_inputs(frame['FirstCar'].to_numpy(), frame[['Tr3', 'Tr4']].to_numpy())
    coordinates = frame[['Xreal', 'Yreal']].to_numpy(dtype=float)
    if np.abs(coordinates).max() > np.finfo(np.float32).max:
        raise ValueError('Xreal/Yreal exceed the model coordinate range')
    if np.equal(coordinates, 0).all():
        raise ValueError('Xreal/Yreal are all zero; this CSV does not supply usable ground coordinates')


def load_data(config):
    frame = load_csv_table(config)
    validate_data(frame, config)
    return frame


def DataLoader_Scene(datasettr, datasettst, datasetval, batch_size):
    return (DataLoader(datasettr, batch_size=batch_size, shuffle=True),
            DataLoader(datasettst, batch_size=batch_size, shuffle=False),
            DataLoader(datasetval, batch_size=batch_size, shuffle=False))


def savelog(log, ct):
    print(log)
    folder = Path.cwd() / 'logs'
    folder.mkdir(exist_ok=True)
    with (folder / ('log-%s.txt' % ct)).open('a', encoding='utf-8') as stream:
        stream.write('\n' + log)


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
