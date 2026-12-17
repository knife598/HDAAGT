"""
test.py —— 测试/评估循环

    test_model(...)   在测试集上跑一遍，返回 (解码坐标, 平均 ADE, 平均 FDE)，
                      并用 CUDA Event 统计平均推理时间。

只在 torch.no_grad() 下前向，不涉及反传、优化器与学习率调度。
输入预处理与训练共用 utilz/prep.py，避免两份实现漂移。

指标口径：px 和 m 均为“车口径”——剔除空槽，只对真实车辆求平均。
"""
import torch

from legacy.utilz.utils import savelog
from legacy.utilz.prep import prep_model_input
from legacy.utilz.decode import agent_metrics, agent_metrics_meters, regression_metrics, regression_metrics_scaled, gmm_metrics


def test_model(model, test_loader, config):
    sos = config['sos']
    eos = config['eos']
    savelog("Starting testing phase", config['ct'])
    model.eval()
    Avg_ADE, Avg_FDE = 0.0, 0.0          # px 车口径
    Avg_ADE_m, Avg_FDE_m = 0.0, 0.0      # m 车口径
    Avg_ADE_mix, Avg_FDE_mix = 0.0, 0.0  # GMM 混合均值（非 oracle）
    Avg_ADE_oracle, Avg_FDE_oracle = 0.0, 0.0  # GMM best-of-K minADE（乐观上界）
    test_size = 0
    with torch.no_grad():
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        for Scene, Target, Adj_Mat_Scene, GridToMeters, Valid in test_loader:
            Scene = Scene.to(config['device'])
            Target = Target.to(config['device'])
            Adj_Mat_Scene = Adj_Mat_Scene.to(config['device'])
            GridToMeters = GridToMeters.to(config['device'])
            Valid = Valid.to(config['device'])

            Scene, Scene_mask, Adj_Mat, Target = prep_model_input(Scene, Adj_Mat_Scene, Target, sos, eos, config)
            Pred_target = model(Scene, Scene_mask, Adj_Mat)

            Target_xy = Target[:, 1:-1, :, config['xy_indx']]  # 去掉 SOS/EOS，只留 xy
            if config.get('output_mode') == 'gmm':
                metric = gmm_metrics(Pred_target[:, 1:-1], Target_xy, Valid,
                                     n_components=int(config.get('gmm_components', 5)),
                                     oracle=True)
                metric_px = None
            elif config.get('output_mode') == 'regression':
                metric = regression_metrics(Pred_target[:, 1:-1], Target_xy, Valid)
                metric_px = None
            elif config.get('output_mode') == 'grid_delta':
                metric = regression_metrics_scaled(Pred_target[:, 1:-1], Target_xy, Valid,
                                                   GridToMeters[:, [0, 2]])
                metric_px = None
            else:
                metric_px = agent_metrics(Pred_target[:, 1:-1], Target_xy,
                                          mode=config.get('decode_mode'), skip_edge_frames=False)
                metric_m = agent_metrics_meters(Pred_target[:, 1:-1], Target_xy, GridToMeters,
                                                mode=config.get('decode_mode'), skip_edge_frames=False)
                metric = metric_m

            test_size += Scene.size(0)
            if config.get('output_mode') in ('regression', 'gmm', 'grid_delta'):
                Avg_ADE_m += metric['ade']
                Avg_FDE_m += metric['fde']
                if config.get('output_mode') == 'gmm':
                    Avg_ADE_oracle += metric['ade_oracle']
                    Avg_FDE_oracle += metric['fde_oracle']
                    Avg_ADE_mix += metric['ade_mixture']
                    Avg_FDE_mix += metric['fde_mixture']
            else:
                Avg_ADE += metric_px['ade']
                Avg_FDE += metric_px['fde']
                Avg_ADE_m += metric_m['ade']
                Avg_FDE_m += metric_m['fde']
        end_event.record()
        torch.cuda.synchronize()

        Avg_inference_time = start_event.elapsed_time(end_event) / test_size
        n_batches = max(1, len(test_loader))
        Avg_ADE /= n_batches
        Avg_FDE /= n_batches
        Avg_ADE_m /= n_batches
        Avg_FDE_m /= n_batches
        Avg_ADE_oracle /= n_batches
        Avg_FDE_oracle /= n_batches
        Avg_ADE_mix /= n_batches
        Avg_FDE_mix /= n_batches

        if config.get('output_mode') == 'gmm':
            log = (f"ADE is : {Avg_ADE_m:.3f} m  (top-1, 车口径)\n "
                   f"FDE is: {Avg_FDE_m:.3f} m \n "
                   f"ADE mixture: {Avg_ADE_mix:.3f} m, FDE mixture: {Avg_FDE_mix:.3f} m  (混合均值)\n "
                   f"ADE minADE_K: {Avg_ADE_oracle:.3f} m, FDE minADE_K: {Avg_FDE_oracle:.3f} m  (best-of-K, 乐观上界)\n "
                   f"Inference time: {1000*Avg_inference_time:.3f} ms")
        elif config.get('output_mode') in ('regression', 'grid_delta'):
            log = (f"ADE is : {Avg_ADE_m:.3f} m  (车口径, 剔除空槽)\n "
                   f"FDE is: {Avg_FDE_m:.3f} m \n "
                   f"Inference time: {1000*Avg_inference_time:.3f} ms")
        else:
            log = (f"ADE is : {Avg_ADE:.3f} px | {Avg_ADE_m:.3f} m  (车口径, 剔除空槽)\n "
                   f"FDE is: {Avg_FDE:.3f} px | {Avg_FDE_m:.3f} m \n "
                   f"Inference time: {1000*Avg_inference_time:.3f} ms")
        savelog(log, config['ct'])
        if config.get('output_mode') in ('regression', 'gmm', 'grid_delta'):
            return None, Avg_ADE_m, Avg_FDE_m
        return None, Avg_ADE, Avg_FDE


if __name__ == "__main__":
    print("Yohoooo, Ran a Wrong Script!")
