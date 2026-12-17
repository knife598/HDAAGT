"""Map source CSV fields to the scene pipeline's canonical columns."""
import csv

import numpy as np
import pandas as pd


SIGNAL_COLUMNS = ('Tr1', 'Tr2', 'Tr3', 'Tr4')
BASE_FEATURES = ('Xreal', 'Yreal', 'Zone', *SIGNAL_COLUMNS)
MISSING_VALUES = {**dict.fromkeys(SIGNAL_COLUMNS, 0), 'Lane': 0, 'FirstCar': -1}


def feature_columns(config):
    fields = (*BASE_FEATURES, 'Cls') if 'agent_type_vocab_size' in config else BASE_FEATURES
    if config.get('lane_feature'):
        fields = (*fields, 'Lane')
    return (*fields, 'FirstCar') if 'signal_by_zone' in config else fields


def validate_countdown_inputs(first_car, countdowns):
    if ((first_car != -1) & (first_car != 0) & (first_car != 1)).any():
        raise ValueError('FirstCar must contain -1, 0 or 1')
    validate_countdowns(countdowns)


def validate_countdowns(countdowns):
    if not ((countdowns >= 0) | (countdowns == -1)).all():
        raise ValueError('Countdowns must contain -1 (yellow) or nonnegative seconds')


def csv_columns(config):
    fields = ('Frame', 'ID', *feature_columns(config))
    if 'csv_columns' not in config:
        return dict(zip(fields, fields))
    mapping = config['csv_columns']
    if not isinstance(mapping, dict) or mapping.keys() - set(fields):
        raise ValueError(f'csv_columns must map fields from {fields}')
    columns = {field: mapping.get(field, field) for field in fields}
    present = []
    for field, column in columns.items():
        if column is None and field in MISSING_VALUES:
            continue
        if not ((isinstance(column, str) and column.strip())
                or (type(column) is int and column >= 0)):
            raise ValueError(f'csv_columns[{field}] requires a header name or a zero-based index')
        present.append(column)
    if len({type(column) for column in present}) != 1:
        raise ValueError('csv_columns must use header names or zero-based indices consistently')
    if len(set(present)) != len(present):
        raise ValueError('csv_columns must select distinct source columns')
    return columns


def _first_record(path):
    with open(path, newline='', encoding='utf-8-sig') as stream:
        for record in csv.reader(stream):
            if record:
                return record
    raise ValueError(f'{path}: CSV is empty')


def _numeric_rows(frame):
    if frame.empty:
        raise ValueError('CSV must contain at least one observation')
    for column in frame.columns:
        values = pd.to_numeric(frame[column], errors='coerce')
        if not np.isfinite(values.to_numpy(dtype=np.float64)).all():
            raise ValueError(f'{column} must contain finite numeric values')
        if column in ('Frame', 'ID'):
            if pd.api.types.is_integer_dtype(values):
                fits = int(values.min()) >= -(2**63) and int(values.max()) < 2**63
            else:
                fits = ((values >= -(2**63)) & (values < 2**63) & (values == np.floor(values))).all()
            if not fits:
                raise ValueError(f'{column} must contain signed 64-bit integer values')
            values = values.astype('int64')
        frame[column] = values
    if frame.duplicated(['Frame', 'ID']).any():
        raise ValueError('duplicate Frame/ID rows must be resolved before training')
    return frame.sort_values(['Frame', 'ID'], kind='stable').reset_index(drop=True)


def loadcsv(frmpath, Header):
    """Read the legacy numeric CSV with its original header or without a header."""
    first = _first_record(frmpath)
    has_header = first[0] == 'Frame'
    if has_header and first != list(Header):
        raise ValueError('CSV header order must match Headers')
    frame = pd.read_csv(frmpath, header=0 if has_header else None, float_precision='round_trip')
    if frame.shape[1] != len(Header):
        raise ValueError(f'CSV has {frame.shape[1]} columns; expected {len(Header)}')
    frame.columns = Header
    return _numeric_rows(frame)


def load_csv_table(config):
    path = config['detection_path']
    mapping = csv_columns(config)
    first = _first_record(path)
    present = {field: source for field, source in mapping.items() if source is not None}
    if 'Headers' in config and first[0] not in present.values():
        # Existing configurations also accept their original headerless CSV.
        try:
            float(first[0])
        except ValueError:
            pass
        else:
            header = config['Headers']
            if len(first) != len(header):
                raise ValueError(f'{path}: legacy CSV requires {len(header)} columns or csv_columns')
            present = {field: header.index(field) for field in present}
    positional = isinstance(present['Frame'], int)
    for field, source in present.items():
        count = int(source < len(first)) if positional else first.count(source)
        if count != 1:
            raise ValueError(f'{path}: expected one source column {source!r} for {field}')
    frame = pd.read_csv(path, header=None if positional else 0, usecols=list(present.values()),
                        encoding='utf-8-sig', float_precision='round_trip')
    frame.rename(columns={source: field for field, source in present.items()}, inplace=True)
    if config.get('lane_feature') and mapping['Lane'] is not None:
        lane_text = frame['Lane'].astype('string').str.strip()
        missing_lane = lane_text.isna() | lane_text.eq('')
        lane_values = pd.to_numeric(frame['Lane'], errors='coerce')
        invalid_lane = lane_values.isna() & ~missing_lane
        if invalid_lane.any():
            raise ValueError('Lane must contain 0, 1, 2 or an empty value')
        frame['Lane'] = lane_values.fillna(0)
    if config.get('signal_phase_only'):
        signal_fields = [field for field in ('Tr3', 'Tr4') if mapping[field] is not None]
        values = frame[signal_fields].to_numpy()
        validate_countdowns(values)
        frame[signal_fields] = np.where(values == -1, -1, (values > 0).astype(np.float64))
    for field, source in mapping.items():
        if source is None:
            frame[field] = MISSING_VALUES[field]
    frame = _numeric_rows(frame[list(mapping)].copy())
    if config.get('signal_countdown_as_state'):
        signal_fields = [field for field in SIGNAL_COLUMNS if mapping[field] is not None]
        values = frame[signal_fields].to_numpy()
        validate_countdowns(values)
        # The original graph and motion baselines use 1=green, 2=yellow, 3=red.
        frame[signal_fields] = np.select([values == 0, values == -1], [1, 2], default=3)
    return frame
