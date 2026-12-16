"""Versioned checkpoints prevent mixing old class outputs with meter outputs."""
import torch

from models.HDAAGT import HDAAGT
from utilz.config import model_signature, validate_motion_baseline
from utilz.interactions import direct_front_indices, waiting_queue_mask
from utilz.lane_routes import LaneRouteCorrection
from utilz.startup import FirstCarLaunch, delay_following_trajectories, delay_until_green


LEGACY_MODEL_VERSION = 'HDAAGT-continuous-meters-v1'
EXTENDED_MODEL_VERSION = 'HDAAGT-continuous-meters-v2'
STARTUP_MODEL_VERSION = 'HDAAGT-continuous-meters-v3'


def model_version(config):
    if config.get('startup_prediction'):
        return STARTUP_MODEL_VERSION
    if config.get('lane_feature') or config.get('graph_attention'):
        return EXTENDED_MODEL_VERSION
    return LEGACY_MODEL_VERSION


def save_checkpoint(path, model, config, history):
    torch.save({
        'model_version': model_version(config),
        'model_signature': model_signature(config),
        'state_dict': model.state_dict(),
        'history': history,
    }, path)


def _read_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get('model_version') not in (
            LEGACY_MODEL_VERSION, EXTENDED_MODEL_VERSION, STARTUP_MODEL_VERSION):
        raise ValueError('checkpoint is not a continuous meter model; train the new model from scratch')
    return checkpoint


def _restore_checkpoint(checkpoint, model, config):
    if checkpoint.get('model_version') != model_version(config):
        raise ValueError('checkpoint model structure does not match this configuration')
    if checkpoint['model_signature'] != model_signature(config):
        raise ValueError('checkpoint model/data settings do not match this configuration')
    model.load_state_dict(checkpoint['state_dict'])


def load_checkpoint(path, model, config, device):
    checkpoint = _read_checkpoint(path, device)
    _restore_checkpoint(checkpoint, model, config)
    return checkpoint


def load_prediction_checkpoint(path, config, device, *, on_loaded=None):
    checkpoint = _read_checkpoint(path, device)
    baseline = checkpoint['model_signature'].get('motion_baseline', 'constant_velocity')
    model_config = dict(config, motion_baseline=baseline)
    validate_motion_baseline(model_config)
    model = HDAAGT(model_config).to(device)
    _restore_checkpoint(checkpoint, model, model_config)
    if on_loaded is not None:
        on_loaded(path, checkpoint)
    return model.eval()


class TrajectoryEnsemble(torch.nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = torch.nn.ModuleList(models)

    def forward(self, scene, scene_mask, adjacency, valid):
        predictions = [model(scene, scene_mask, adjacency, valid) for model in self.models]
        return torch.stack(predictions).mean(dim=0)


class StationaryForecast(torch.nn.Module):
    def __init__(self, model, history_radius, prediction_radius):
        super().__init__()
        self.model = model
        self.history_radius = history_radius
        self.prediction_radius = prediction_radius

    def forward(self, scene, scene_mask, adjacency, valid):
        prediction = self.model(scene, scene_mask, adjacency, valid)
        anchor = scene[:, -1:, :, :2]
        recent_travel = torch.linalg.vector_norm(scene[:, -6:, :, :2] - anchor, dim=-1)
        recent_travel = recent_travel.masked_fill(~valid[:, -6:], 0.0).amax(dim=1)
        predicted_travel = torch.linalg.vector_norm(prediction - anchor, dim=-1).amax(dim=1)
        stopped = (valid[:, -1] & (recent_travel <= self.history_radius)
                   & (predicted_travel <= self.prediction_radius))
        return torch.where(stopped[:, None, :, None], anchor, prediction)


class QueueForecast(torch.nn.Module):
    def __init__(self, startup_model, baseline, config):
        super().__init__()
        self.startup_model = startup_model
        self.baseline = baseline
        self.config = config
        self.inference_modules = config.get('inference_modules', {})
        self.weight = float(config['queue_startup_weight'])
        sample_interval = config['dwn_smple'] / config['frame_rate_hz']
        self.delay_steps = round(float(config.get('queue_reaction_delay_s', 0.0)) / sample_interval)
        self.start_distance = float(config['startup_move_speed_mps']) * sample_interval
        self.first_car_launch = FirstCarLaunch(config) if 'queue_green_profile' in config else None
        self.lane_routes = LaneRouteCorrection(config) if 'lane_routes' in config else None

    def forward(self, scene, scene_mask, adjacency, valid, return_startup=False,
                green_phase_age_steps=None, red_release_offset_frames=None):
        ordinary = self.baseline(scene, scene_mask, adjacency, valid)
        startup, logits = self.startup_model(
            scene, scene_mask, adjacency, valid, return_startup=True)
        waiting = waiting_queue_mask(scene, valid, self.config)
        prediction = ordinary
        if self.inference_modules.get('queue_startup_model', True):
            prediction = torch.where(waiting[:, None, :, None],
                                     torch.lerp(ordinary, startup, self.weight), ordinary)
        last = scene[:, -1]
        first_car = last[..., self.config['first_car_index']] == 1
        front = direct_front_indices(last, valid[:, -1], self.config)
        if (self.first_car_launch is not None and green_phase_age_steps is not None
                and self.inference_modules.get('green_start', True)):
            prediction = self.first_car_launch(
                prediction, last, waiting & first_car & (front < 0), green_phase_age_steps,
                history=scene, history_valid=valid)
        if (red_release_offset_frames is not None and 'queue_red_guard_margin_s' in self.config
                and self.inference_modules.get('red_release_guard', True)):
            release = torch.full_like(front, -1)
            for zone, light in self.config['signal_by_zone'].items():
                red = (last[..., 2] == zone) & (last[..., 4 + light] > 0)
                release = torch.where(red, red_release_offset_frames[:, light - 1, None], release)
            prediction = delay_until_green(
                prediction, last[..., :2], waiting & first_car & (front < 0), release,
                int(self.config['dwn_smple']), self.start_distance)
        if self.delay_steps and self.inference_modules.get('follower_delay', True):
            prediction = delay_following_trajectories(prediction, last[..., :2], waiting, first_car,
                                                       front, self.delay_steps, self.start_distance)
        if self.lane_routes is not None and self.inference_modules.get('lane_routes', True):
            prediction = self.lane_routes(prediction, scene, valid, waiting)
        return (prediction, logits) if return_startup else prediction


def configure_inference(model, config, *, on_loaded=None):
    if 'queue_baseline_checkpoint' in config:
        if isinstance(model, TrajectoryEnsemble):
            raise ValueError('queue forecasts require one startup checkpoint')
        device = next(model.parameters()).device
        baseline_config = dict(config, startup_prediction=False)
        baseline = load_prediction_checkpoint(config['queue_baseline_checkpoint'], baseline_config, device,
                                              on_loaded=on_loaded)
        model = QueueForecast(model, baseline, config).to(device)
    if 'stationary_history_radius_m' in config:
        model = StationaryForecast(model, float(config['stationary_history_radius_m']),
                                   float(config['stationary_prediction_radius_m']))
    return model.eval()


def load_inference_model(paths, config, device, *, on_loaded=None):
    models = [load_prediction_checkpoint(path, config, device, on_loaded=on_loaded) for path in paths]
    model = models[0] if len(models) == 1 else TrajectoryEnsemble(models)
    return configure_inference(model, config, on_loaded=on_loaded)
