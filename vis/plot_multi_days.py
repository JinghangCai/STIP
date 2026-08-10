from my.vis.visutil.STIP_config import *
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime, timedelta
import os

time_interval = 5
train_ratio, val_ratio, test_ratio = 0.6, 0.2, 0.2


def plot_flow(dataset_num,
              flows,
              pred_begin_index,
              save_dir,
              save_file_name,
              linewidths,
              labels,
              colors,
              linestyles,
              alphas,
              title,
              x_label,
              y_label):
    dataset_config = dataset_configs[dataset_num]
    timesteps_num = dataset_config["timesteps_num"]
    start_date = dataset_config["start_date"]

    begin_index = int(timesteps_num * (train_ratio + val_ratio)) + pred_begin_index

    # 1. 计算 begin_index 对应的起始时刻
    begin_time = start_date + timedelta(minutes=begin_index * time_interval)
    date_str = begin_time.strftime("%B %d, %Y")

    # 2. 确定总点数、天数及时间刻度间隔
    total_points = len(flows[0])  # 所有天的总点数
    days = total_points // 288  # 假设数据为整天的倍数
    if days == 0:
        days = 1  # 至少1天

    # 根据天数智能选择主刻度间隔（小时）
    if days <= 2:
        interval_hours = 6
    elif days <= 5:
        interval_hours = 12
    else:
        interval_hours = 24

    step_points = interval_hours * 12  # 每个点5分钟，1小时=12点
    positions = list(range(0, total_points, step_points))
    # 生成标签：如果间隔≤12小时，显示“日期 时间”，否则仅显示日期
    labels_xticks = []
    for pos in positions:
        cur_time = begin_time + timedelta(minutes=pos * 5)  # 每个点5分钟
        if interval_hours <= 12:
            labels_xticks.append(cur_time.strftime("%m/%d %H:00"))
        else:
            labels_xticks.append(cur_time.strftime("%m/%d"))
    # 如果标签太多，只保留部分（避免重叠），但这里已按天数选择间隔，一般不会太密

    # IEEE T-ITS 双栏图设置（宽度约7英寸，高度3-4英寸）
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman'],
        'font.size': 9,
        'axes.labelsize': 9,
        'axes.titlesize': 10,
        'axes.linewidth': 0.8,
        'legend.fontsize': 9,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
        'mathtext.fontset': 'stix',
    })

    # 双栏尺寸：宽度7.0，高度3.0（可调整）
    fig_width = 7.0
    fig_height = 3.0
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    x = np.arange(total_points)  # 时间点索引

    # 绘制各条曲线
    for i, f in enumerate(flows):
        plt.plot(x, f, linewidth=linewidths[i], linestyle=linestyles[i],
                 label=labels[i], color=colors[i], alpha=alphas[i])

    ax.set_title(title, fontweight='bold', pad=8, fontsize=10)
    ax.set_xlabel(x_label, fontweight='bold', labelpad=2)
    ax.set_ylabel(y_label, fontweight='bold', labelpad=2)

    # 设置主刻度
    ax.set_xticks(positions)
    ax.set_xticklabels(labels_xticks, rotation=45, ha='right')

    # 设置次刻度（每小时，可选）
    ax.set_xticks(np.arange(0, total_points, 12), minor=True)  # 每小时

    ax.tick_params(axis='both', pad=2)
    ax.tick_params(which='minor', length=1.5, width=0.6)

    # 图例
    ax.legend(loc='best', frameon=True,
              fancybox=True, shadow=False,
              edgecolor='gray', framealpha=0.8,
              borderpad=0.4, handlelength=1.5,
              handletextpad=0.5, borderaxespad=0.5)

    # 网格线（主次）
    ax.grid(True, linestyle='--', alpha=0.5, linewidth=0.5, which='both')
    ax.grid(which='minor', linestyle=':', alpha=0.3, linewidth=0.3)

    plt.tight_layout(pad=1.0)

    if save_dir is not None and save_file_name is not None:
        save_dir = f"my/vis/pic/{save_dir}"
        os.makedirs(save_dir, exist_ok=True)
        filename = f"{save_file_name}.jpg"
        filepath = os.path.join(save_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight', pad_inches=0.05)
        pdf_filepath = os.path.join(save_dir, f"{save_file_name}.pdf")
        plt.savefig(pdf_filepath, format='pdf', dpi=300,
                    bbox_inches='tight', pad_inches=0.05)

    plt.show()
    plt.close()
    return date_str


def get_pred_target(model, begin_index, pred_days, sample_node_index):
    prediction, target = model.get_prediction_target(
        begin_index, pred_days * 24 * 60 // (time_interval * model.horizon))
    prediction = prediction.detach().cpu().numpy()[:, sample_node_index]
    target = target.detach().cpu().numpy()[:, sample_node_index]
    return prediction, target
