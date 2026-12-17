"""Regression checks for the main-backbone / jwj-GMM merge."""
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd
import torch

from models.HDAAGT import HDAAGT
from utilz.checkpoint import (
    LaneForecast, QueueForecast, StationaryForecast, load_checkpoint, save_checkpoint,
)
from utilz.config import load_config, prepare_config
from utilz.csv_input import load_csv_table
from utilz.decode import prediction_metric_sums
from utilz.losses import build_criterion, compute_loss
from utilz.multimodal import (
    map_candidates, pack_gmm, point_prediction, trajectory_probabilities, unpack_gmm,
)
from utilz.prep import prepare_history
from utilz.utils import Scene_Process, Scenes


ROOT = Path(__file__).resolve().parents[1]


class MergeGmmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def config(self):
        config = load_config(ROOT / 'configs/config_sind_gmm_full.yaml')
        config.update(Nnodes=4, hidden_size=128, device='cpu', batch_size=2, dropout=0.0)
        return config

    def history(self, config):
        steps = config['sl'] // config['dwn_smple']
        scene = torch.zeros(2, steps, config['Nnodes'], config['input_size'])
        scene[:, :, 0, 0] = torch.arange(steps) * 0.3
        scene[:, :, 1, 1] = torch.arange(steps) * 0.2
        valid = torch.zeros(scene.shape[:3], dtype=torch.bool)
        valid[:, :, :2] = True
        adjacency = torch.zeros(*scene.shape[:3], config['Nnodes'])
        return scene, valid, adjacency

    def test_forward_backward_all_objectives_and_empty_slots(self):
        config = self.config()
        scene, valid, adjacency = self.history(config)
        model = HDAAGT(config)
        for kind in ('gmm_nll', 'gmm_wta', 'gmm_dad', 'gmm_mtr', 'gmm_nll_wta'):
            config['loss_type'] = kind
            model.zero_grad(set_to_none=True)
            outputs = model(scene, prepare_history(scene, valid), adjacency, valid)
            self.assertEqual(outputs.shape, (2, 15, 4, 15))
            means = unpack_gmm(outputs)[1]
            self.assertTrue(torch.equal(means[:, :, 2:], torch.zeros_like(means[:, :, 2:])))
            loss = compute_loss(outputs, scene[..., :2] + 0.4, valid, config, build_criterion(config))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(parameter.grad is None or torch.isfinite(parameter.grad).all()
                                for parameter in model.parameters()))
            empty_loss = compute_loss(
                outputs.detach(), scene[..., :2], torch.zeros_like(valid),
                config, build_criterion(config))
            self.assertEqual(float(empty_loss), 0.0)

    def test_trajectory_selection_and_candidate_rules(self):
        logits = torch.tensor([[[[8., -8.]]], [[[-3., 3.]]]]).transpose(0, 1)
        means = torch.tensor([[1., 0.], [8., 0.], [2., 0.], [9., 0.]]).view(1, 2, 1, 2, 2)
        scales = torch.zeros_like(means)
        outputs = pack_gmm(logits, means, scales)
        selected = point_prediction(outputs)
        self.assertTrue(torch.equal(selected, means[..., 0, :]))
        shifted = map_candidates(outputs, lambda candidate: candidate + 3)
        self.assertTrue(torch.equal(unpack_gmm(shifted)[0], logits))
        self.assertTrue(torch.equal(unpack_gmm(shifted)[2], scales))
        self.assertTrue(torch.equal(unpack_gmm(shifted)[1], means + 3))
        valid = torch.ones(1, 2, 1, dtype=torch.bool)
        sums = prediction_metric_sums(outputs, means[..., 1, :], valid)
        self.assertEqual(float(sums['oracle'][0]), 0.0)
        self.assertEqual(float(sums['oracle'][2]), 0.0)
        self.assertGreater(float(sums['top1'][0]), 0.0)
        self.assertTrue(torch.allclose(trajectory_probabilities(outputs).sum(-1), torch.ones(1, 1)))

    def test_checkpoint_roundtrip_and_deterministic_compatibility(self):
        config = self.config()
        scene, valid, adjacency = self.history(config)
        for mode in ('gmm', 'regression'):
            settings = dict(config, output_mode=mode)
            model = HDAAGT(settings).eval()
            expected = model(scene, prepare_history(scene, valid), adjacency, valid)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'weights.pth'
                save_checkpoint(path, model, settings, {'best_epoch': 1})
                restored = HDAAGT(settings).eval()
                load_checkpoint(path, restored, settings, 'cpu')
                actual = restored(scene, prepare_history(scene, valid), adjacency, valid)
                self.assertTrue(torch.equal(expected, actual))

    def test_moving_candidate_is_projected_onto_a_lane(self):
        config = load_config(ROOT / 'configs/config_changchun_continue_train.yaml')
        config['queue_geometry'] = {3: [0., 0., -1., 0.]}
        steps = 30
        scene = torch.zeros(1, steps, 1, config['input_size'])
        scene[0, :, 0, 0] = torch.linspace(-3., 0., steps)
        scene[..., 2] = 3
        scene[..., config['lane_feature_index']] = 1
        scene[..., config['first_car_index']] = -1
        valid = torch.ones(1, steps, 1, dtype=torch.bool)
        forward = torch.arange(1., 11.)
        candidate_a = torch.stack((forward, torch.full_like(forward, 0.8)), dim=-1)
        candidate_b = torch.stack((forward, torch.full_like(forward, 1.2)), dim=-1)
        means = torch.stack((candidate_a, candidate_b), dim=-2)[None, :, None]
        outputs = pack_gmm(torch.zeros(1, 10, 1, 2), means, torch.zeros_like(means))

        class FixedModel(torch.nn.Module):
            def forward(self, *args):
                return outputs

        with tempfile.TemporaryDirectory() as directory:
            straight = [[float(x), 0.] for x in range(-20, 51)]
            turn = [[0., float(y)] for y in range(-20, 51)]
            routes = {'3': {'1': {'straight': straight, 'left': turn},
                            '2': {'straight': straight, 'right': turn}}}
            path = Path(directory) / 'routes.json'
            path.write_text(json.dumps(routes), encoding='utf-8')
            config['lane_routes'] = {'path': str(path), 'weight': 0.6}
            wrapped = LaneForecast(FixedModel(), config)
            corrected = wrapped(scene, None, None, valid)
            actual = unpack_gmm(corrected)[1]
            self.assertTrue((actual[..., 1].abs() < means[..., 1].abs()).any())
            self.assertTrue(torch.equal(unpack_gmm(corrected)[0], unpack_gmm(outputs)[0]))

    def test_recording_boundaries_and_headerless_input(self):
        config = self.config()
        config.update(sl=8, future=8, sw=2, sn=2, dwn_smple=2,
                      train_ratio=0.5, val_ratio=0.25, ct='merge-regression')
        rows = [[frame, 1, frame * 0.1, 2.0, 0, 0, 0, 0, 0]
                for low in (0, 100) for frame in range(low, low + 80)]
        fields = ['Frame', 'ID', 'Xreal', 'Yreal', 'Zone', 'Tr1', 'Tr2', 'Tr3', 'Tr4']
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'merged.csv'
            pd.DataFrame(rows, columns=fields).to_csv(path, index=False)
            path.with_suffix('.meta.json').write_text(json.dumps({'recordings': [
                {'frame_start': 0, 'frame_end': 79},
                {'frame_start': 100, 'frame_end': 179},
            ]}), encoding='utf-8')
            config['detection_path'] = str(path)
            prepare_config(config)
            table = load_csv_table(config)
            self.assertEqual(set(table['Lane']), {0})
            datasets = Scene_Process(Scenes(config), Scenes(config), Scenes(config), table, config)
            self.assertTrue(all(len(dataset) for dataset in datasets))
            for dataset in datasets:
                for frames in dataset.Fr:
                    self.assertTrue(max(frames) <= 79 or min(frames) >= 100)
            table.drop(columns='Lane').to_csv(path, index=False, header=False)
            config['Headers'] = fields
            self.assertEqual(len(load_csv_table(config)), len(rows))

    def test_queue_rules_apply_to_every_candidate(self):
        config = load_config(ROOT / 'configs/config_changchun_queue_eval.yaml')
        config.pop('lane_routes')
        config.pop('queue_green_profile')
        config.pop('queue_red_guard_margin_s')
        config.update(Nnodes=3, output_mode='gmm', gmm_components=2)
        scene = torch.zeros(1, 30, 3, config['input_size'])
        scene[..., 2] = 3
        scene[..., config['lane_feature_index']] = 1
        scene[..., config['first_car_index']] = 0
        scene[:, :, 0, config['first_car_index']] = 1
        scene[:, :, :2, :2] = torch.tensor([[-31.979, 19.2601], [-31.979, 24.2601]])
        valid = torch.ones(1, 30, 3, dtype=torch.bool)
        adjacency = torch.zeros(1, 30, 3, 3)
        means = scene[:, -1:, :, :2].unsqueeze(-2).repeat(1, 30, 1, 2, 1)
        means[:, :, :, 0, 1] -= torch.arange(30).view(1, 30, 1) * 0.2
        means[:, :, :, 1, 1] -= torch.arange(30).view(1, 30, 1) * 0.4
        outputs = pack_gmm(torch.zeros(1, 30, 3, 2), means, torch.zeros_like(means))

        class FixedModel(torch.nn.Module):
            def __init__(self, prediction):
                super().__init__()
                self.prediction = prediction

            def forward(self, *args, return_startup=False):
                logits = torch.zeros(1, 3, 31)
                return (self.prediction, logits) if return_startup else self.prediction

        ordinary = point_prediction(outputs)
        queue = QueueForecast(FixedModel(outputs), FixedModel(ordinary), config)
        actual = queue(scene, None, adjacency, valid)
        expected = torch.stack([
            queue.correct(means[..., component, :], ordinary, scene, valid, None, None,
                          retain_candidates=True)
            for component in range(2)
        ], dim=-2)
        self.assertTrue(torch.equal(unpack_gmm(actual)[1], expected))
        frozen = StationaryForecast(FixedModel(outputs), 0.1, 100.0)
        corrected = frozen(scene, None, adjacency, valid)
        anchors = scene[:, -1:, :, :2].unsqueeze(-2).expand_as(means)
        self.assertTrue(torch.equal(unpack_gmm(corrected)[1], anchors))

    def test_startup_gmm_and_lane_projection(self):
        config = load_config(ROOT / 'configs/config_changchun_continue_train.yaml')
        config.update(Nnodes=3, hidden_size=128, output_mode='gmm', gmm_components=3,
                      loss_type='gmm_nll', device='cpu')
        prepare_config(config)
        scene, valid, adjacency = self.history(config)
        scene[..., 2] = 3
        scene[..., config['lane_feature_index']] = 1
        scene[..., config['first_car_index']] = -1
        model = HDAAGT(config)
        outputs, startup = model(
            scene, prepare_history(scene, valid), adjacency, valid, return_startup=True)
        self.assertEqual(outputs.shape, (2, 30, 3, 15))
        self.assertEqual(startup.shape, (2, 3, 31))
        self.assertTrue(torch.isfinite(outputs).all())
        loss = compute_loss(
            outputs, scene[..., :2], valid, config, build_criterion(config))
        loss.backward()
        self.assertTrue(all(parameter.grad is None or torch.isfinite(parameter.grad).all()
                            for parameter in model.parameters()))

        with tempfile.TemporaryDirectory() as directory:
            routes = {}
            for zone in config['queue_geometry']:
                routes[str(zone)] = {
                    '1': {'straight': [[-50., 0.], [100., 0.]],
                          'left': [[-50., 0.], [0., 50.]]},
                    '2': {'straight': [[-50., 0.], [100., 0.]],
                          'right': [[-50., 0.], [0., -50.]]},
                }
            path = Path(directory) / 'routes.json'
            path.write_text(json.dumps(routes), encoding='utf-8')
            config['lane_routes'] = {'path': str(path), 'weight': 0.6}
            wrapped = LaneForecast(model.eval(), config)
            corrected = wrapped(scene, prepare_history(scene, valid), adjacency, valid)
            self.assertEqual(corrected.shape, outputs.shape)
            self.assertTrue(torch.isfinite(corrected).all())


if __name__ == '__main__':
    unittest.main()
