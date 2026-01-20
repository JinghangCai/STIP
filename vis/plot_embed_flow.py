import matplotlib as mpl
import os
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from my.model.STIP import *
from visutil.STIP_get_model import *
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from matplotlib.patches import ConnectionPatch

# ==================== IEEE T-ITS 图片设置 ====================
# 设置字体为Times New Roman
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['Times New Roman']
mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['font.size'] = 9  # 论文中实际字体大小9-10磅
mpl.rcParams['axes.titlesize'] = 10  # 标题稍微大一点
mpl.rcParams['axes.labelsize'] = 9  # 坐标轴标签大小
mpl.rcParams['xtick.labelsize'] = 9  # x轴刻度标签大小
mpl.rcParams['ytick.labelsize'] = 9  # y轴刻度标签大小
mpl.rcParams['legend.fontsize'] = 9  # 图例字体大小
mpl.rcParams['figure.dpi'] = 300  # 设置DPI

# 双栏宽度设置
figure_height = 4  # inches (5-9 inches之间，根据需求调整)
double_column_width = 3.5 + figure_height / 2  # inches

# 创建图形
fig = plt.figure(figsize=(double_column_width, figure_height))

# ==================== 田字格布局设置 ====================
# 创建GridSpec布局：2行2列
from matplotlib.gridspec import GridSpec

# 计算比例 - 让右侧子图宽度变小，使横轴变短
# 我们减小右侧子图的宽度比例
left_width_ratio = figure_height / 2  # 左侧宽度比例
right_width_ratio = double_column_width - figure_height / 2  # 减小右侧宽度比例，使横轴变短

# 高度比例
height_ratio = figure_height / 2  # 每个子图高度为总高度的一半

# 创建GridSpec，设置宽度比例，将间距调整到极小值
gs = GridSpec(2, 2,
              width_ratios=[left_width_ratio, right_width_ratio],  # 列宽比例
              height_ratios=[height_ratio, height_ratio],  # 行高比例
              wspace=0.00,  # 极小的列间距
              hspace=0.00,  # 极小的行间距
              figure=fig)

ax1 = fig.add_subplot(gs[0, 0])
ax1.set_title(r't-SNE Visualization of $E_i^{\mathrm{S}}$', fontweight='bold', pad=5)
ax1.tick_params(axis='both', which='both',
                bottom=False, top=False, left=False, right=False,  # 隐藏刻度线
                labelbottom=False, labelleft=False)  # 隐藏刻度标签
# ax1.text(-0.15, 0.5, 'Fine-grained Layer', transform=ax1.transAxes, fontsize=9,
#          rotation=90, verticalalignment='center', horizontalalignment='center')

ax1.text(0.05, 0.95, '$i=1$', transform=ax1.transAxes, fontsize=9,
         verticalalignment='top', horizontalalignment='left',
         fontweight='bold')

# 右上角子图 (宽3 inches, 高2 inches)
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_title('Traffic Flow in a Cluster', fontweight='bold', pad=5)  # 设置上标题为555，增加pad值
# 隐藏横轴刻度标签和刻度线
ax2.tick_params(axis='x', which='both', labelbottom=False, bottom=False)
# 将纵轴刻度移到右边
ax2.yaxis.tick_right()
# 设置纵轴标签为444，放在右边
ax2.set_ylabel('444', rotation=90, fontsize=9)
ax2.yaxis.set_label_position("right")
# 去掉横轴标签文字（不设置xlabel）

# 左下角子图 (宽2.5 inches, 高2 inches)
ax3 = fig.add_subplot(gs[1, 0])
# 不要上标题（不设置标题）
# 隐藏刻度线和刻度标签，但保留边框
ax3.tick_params(axis='both', which='both',
                bottom=False, top=False, left=False, right=False,  # 隐藏刻度线
                labelbottom=False, labelleft=False)  # 隐藏刻度标签
# 在左边添加标签333
# ax3.text(-0.15, 0.5, 'Coarse-grained Layer', transform=ax3.transAxes, fontsize=9,
#          rotation=90, verticalalignment='center', horizontalalignment='center')

ax3.text(0.05, 0.95, '$i=2$', transform=ax3.transAxes, fontsize=9,
         verticalalignment='top', horizontalalignment='left')

# 右下角子图 (宽3 inches, 高2 inches)
ax4 = fig.add_subplot(gs[1, 1])
# 不要上标题（不设置标题）
# 将纵轴刻度移到右边
ax4.yaxis.tick_right()
# 设置纵轴标签为666，放在右边
ax4.set_ylabel('666', rotation=90, fontsize=9)
ax4.yaxis.set_label_position("right")
# 设置x轴标签
ax4.set_xlabel('X axis label')

# ==================== 为子图添加示例数据 ====================
dataset_num = 7
node_num_list = [883, 700, 650, 600]
node_num_str = "_".join(str(num) for num in node_num_list)
pth = checkpoints_downsample[dataset_num][f"STIP_{node_num_str}"]
model = Model(
    ckpt_path=rf".\checkpoints\STIP\PEMS0{dataset_num}_300_96_12\{pth}\STIP_best_val_MAE.pt",
    cfg_path=rf"checkpoints\STIP\PEMS0{dataset_num}_300_96_12\{pth}\PEMS0{dataset_num}.py",
    model_name="STIP"
)
E_S_list_avg = [model.model.ES]
for i in range(model.model.layer_num - 1):
    if i < len(model.model.node_num_list) - 1:
        cluster_ids_i = model.model.clustering_list[i](E_S_list_avg[i])
        E_S_list_avg.append(cluster_mean_embeddings(E_S_list_avg[-1], cluster_ids_i,
                                                    model.model.node_num_list[i + 1]))
    else:
        E_S_list_avg.append(E_S_list_avg[-1])
clustering_list = [model.model.clustering_list[layer_index].cluster_ids.detach().cpu().numpy()
                   for layer_index in range(model.model.layer_num - 1)]
cluster_to_indices_list = [get_cluster_index_list(cluster_ids)
                           for cluster_ids in clustering_list]
E_S_list_avg = [E_S_list_avg[layer_index].detach().cpu().numpy()
                for layer_index in range(model.model.layer_num - 1)]


def plot_embed(layer_num, ax):
    '''t-SNE - 使用缓存确保结果一致'''
    # 为每个layer_num创建唯一的缓存文件名
    cache_dir = "my/vis/pic/emb_plot/cache/"
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, f"tsne_layer{layer_num}.npy")

    # 检查缓存文件是否存在
    if os.path.exists(cache_file):
        print(f"加载缓存的t-SNE结果: {cache_file}")
        X_tsne = np.load(cache_file)
    else:
        print(f"计算新的t-SNE结果并保存: {cache_file}")
        tsne = TSNE(n_components=2, init='pca', random_state=501)
        X_tsne = tsne.fit_transform(E_S_list_avg[layer_num])
        # 保存到缓存文件
        np.save(cache_file, X_tsne)

    '''嵌入空间可视化'''
    x_min, x_max = X_tsne.min(0), X_tsne.max(0)
    X_norm = (X_tsne - x_min) / (x_max - x_min)  # 归一化

    # 创建图形
    ax.set_facecolor('#ffffff')
    ax.set_facecolor('#ffffff')

    # 绘制所有节点
    nodes_scatter = ax.scatter(X_norm[:, 0], X_norm[:, 1], c='red', s=3,
                               label='Nodes', picker=True, alpha=0.9, edgecolors='w', linewidth=0.3)
    # 手动定义一些颜色
    custom_colors = ['blue', 'green', 'orange', 'black', 'purple',
                     '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
                     '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5',
                     '#c49c94', '#f7b6d2', '#c7c7c7', '#dbdb8d', '#9edae5']

    i = 0
    for cluster in cluster_to_indices_list[layer_num].values():
        print(cluster)
        if len(cluster) > 1:
            for c in cluster:
                ax.scatter(X_norm[c, 0], X_norm[c, 1], c=custom_colors[i % len(custom_colors)],
                           s=3,
                           label='Nodes', picker=True, alpha=0.9, edgecolors='w', linewidth=0.3)
            i += 1
        if i > 4:
            break
    # 定义放大区域（矩形A - 在右上角）
    # 调整这些值以选择您想要放大的区域
    if layer_num == 0:  # 左上角子图
        zoom_x_min, zoom_x_max = 0.95, 1.00  # 右上角区域
        zoom_y_min, zoom_y_max = 0.37, 0.42
    else:  # 左下角子图
        zoom_x_min, zoom_x_max = 0.94, 0.99  # 右上角区域
        zoom_y_min, zoom_y_max = 0.22, 0.27

    # 在主图上绘制矩形框A表示放大区域（在右上角）
    rect_A = Rectangle((zoom_x_min, zoom_y_min),
                       zoom_x_max - zoom_x_min,
                       zoom_y_max - zoom_y_min,
                       linewidth=0.3, edgecolor='gray', facecolor='none',
                       linestyle='-', alpha=0.8, zorder=10)
    ax.add_patch(rect_A)

    # 创建放大图（矩形B - 放在左下角，与矩形A不重叠）
    # 调整放大图的位置和大小
    ax_inset = inset_axes(ax, width="35%", height="35%", loc='lower left',
                          bbox_transform=ax.transAxes)

    # 绘制放大图
    ax_inset.scatter(X_norm[:, 0], X_norm[:, 1], c='red', s=8,
                     label='Nodes', picker=True, alpha=0.9, edgecolors='w', linewidth=0.3)

    # 初始化存储聚类信息的列表
    cluster_info = []

    i = 0
    for cluster_idx, cluster in enumerate(cluster_to_indices_list[layer_num].values()):
        print(f"Cluster {cluster_idx}: {cluster}")

        if len(cluster) > 1:
            # 获取当前聚类的所有点坐标
            cluster_points = X_norm[list(cluster)]

            # 计算聚类中心（均值）
            cluster_center = np.mean(cluster_points, axis=0)

            # 找到离聚类中心最近的点
            distances = np.linalg.norm(cluster_points - cluster_center, axis=1)
            closest_idx = np.argmin(distances)
            representative_point_idx = list(cluster)[closest_idx]

            # 保存聚类信息
            cluster_info.append({
                'color': custom_colors[i % len(custom_colors)],
                'points': list(cluster),
                'representative': representative_point_idx,
                'center': cluster_center
            })

            # 在放大图中绘制当前聚类的点（用特殊颜色）
            for point_idx in cluster:
                ax_inset.scatter(X_norm[point_idx, 0], X_norm[point_idx, 1],
                                 c=custom_colors[i % len(custom_colors)],
                                 s=10, alpha=0.9, edgecolors='w', linewidth=0.5)

            i += 1

        if i > 4:  # 只处理前5个聚类
            break

    # 为每个聚类添加从代表点到其他点的连接线
    for info in cluster_info:
        representative = info['representative']
        rep_point = X_norm[representative]

        # 添加连接线
        for point_idx in info['points']:
            if point_idx != representative:  # 不连接到自身
                other_point = X_norm[point_idx]

                # 绘制连接线
                ax_inset.plot([rep_point[0], other_point[0]],
                              [rep_point[1], other_point[1]],
                              c=info['color'], linewidth=0.5, alpha=0.4,
                              linestyle='-')

    # 设置放大图的显示范围（与矩形A相同）
    ax_inset.set_xlim(zoom_x_min, zoom_x_max)
    ax_inset.set_ylim(zoom_y_min, zoom_y_max)

    # 隐藏放大图的刻度
    ax_inset.set_xticks([])
    ax_inset.set_yticks([])

    # 为放大图添加边框（矩形B）
    for spine in ax_inset.spines.values():
        spine.set_edgecolor('gray')
        spine.set_linewidth(0.3)

    rect_B = Rectangle((0, 0), 1, 1, transform=ax_inset.transAxes,
                       linewidth=0.3, edgecolor='gray', facecolor='none',
                       linestyle='-', alpha=0.7, zorder=10)
    ax_inset.add_patch(rect_B)

    # 使用ConnectionPatch连接矩形A和矩形B的左上角和右下角
    # 左上角连接线
    con1 = ConnectionPatch(
        xyA=(zoom_x_min, zoom_y_max),  # 矩形A的左上角
        xyB=(0, 1),  # 矩形B的左上角（在放大图的坐标系中）
        coordsA=ax.transData,  # 矩形A的坐标系是数据坐标系
        coordsB=ax_inset.transAxes,  # 矩形B的坐标系是放大图的坐标系
        arrowstyle="-", linestyle=':', linewidth=0.3, color='gray', alpha=0.7
    )
    fig.add_artist(con1)

    # 右下角连接线
    con2 = ConnectionPatch(
        xyA=(zoom_x_max, zoom_y_min),  # 矩形A的右下角
        xyB=(1, 0),  # 矩形B的右下角（在放大图的坐标系中）
        coordsA=ax.transData,  # 矩形A的坐标系是数据坐标系
        coordsB=ax_inset.transAxes,  # 矩形B的坐标系是放大图的坐标系
        arrowstyle="-", linestyle=':', linewidth=0.3, color='gray', alpha=0.7
    )
    fig.add_artist(con2)


def plot_sim_flow(ax,
                  samplt_node_index_0,
                  samplt_node_index_1,
                  title,
                  pred_begin_index=98,
                  linewidths=(0.7, 0.7, 0.7, 0.7),
                  colors=('green', 'purple', 'red', 'blue'),
                  linestyles=('-', '-', '-', '-'),
                  alphas=(0.9, 0.9, 0.9, 0.9),
                  x_label='Time (Hour)',
                  y_label='Traffic Flow (vehicles/5min)'
                  ):
    dataset_config = dataset_configs[dataset_num]
    timesteps_num = dataset_config["timesteps_num"]
    start_date = dataset_config["start_date"]

    y_list_0, pred_list_0, _, _ = model.get_pred(pred_begin_index, samplt_node_index_0)
    y_list_1, pred_list_1, _, _ = model.get_pred(pred_begin_index, samplt_node_index_1)

    flows = [y_list_0, y_list_1, pred_list_0, pred_list_1]

    labels = [f'Ground Truth {samplt_node_index_0}',
              f'Ground Truth {samplt_node_index_1}',
              f'Prediction {samplt_node_index_0}',
              f'Prediction {samplt_node_index_1}']

    begin_index = int(timesteps_num * (train_ratio + val_ratio)) + pred_begin_index

    # 1. 计算 begin_index 对应的年月日
    begin_time = start_date + timedelta(minutes=begin_index * time_interval)
    date_str = begin_time.strftime("%B %d, %Y")

    # 2. 计算从 begin_index 开始的每两小时的小时数
    hour_labels = []
    hour_positions = []
    for i in range(0, 24 + 1, 2):  # 每两小时一个标签
        # 计算对应的时间点位置（每5分钟一个点，2小时=24个点）
        position = i * 12  # 12个时间点=1小时，所以i*12=每i小时的位置
        current_time = begin_time + timedelta(hours=i)
        hour_labels.append(current_time.strftime("%H:00"))
        hour_positions.append(position)

    for i, f in enumerate(flows):
        lw = linewidths[i]
        ax.plot(f, linewidth=lw, linestyle=linestyles[i],
                label=labels[i], color=colors[i], alpha=alphas[i])

    # 添加标题和坐标轴标签
    if title is not None:
        ax.set_title(title, fontweight='bold', pad=8, fontsize=10)
    ax.set_xlabel(x_label, fontweight='bold', labelpad=2)
    ax.set_ylabel(y_label, fontweight='bold', labelpad=2)

    # 设置 x 轴刻度 - 每两小时一个刻度
    ax.set_xticks(hour_positions)
    ax.set_xticklabels(hour_labels, rotation=45, ha='right')
    ax.set_xticks(np.arange(0, 288 + 1, 6), minor=True)  # 每半小时次刻度

    # 调整y轴刻度标签的显示
    ax.tick_params(axis='both', pad=2)  # 减小刻度标签与轴的距离
    ax.tick_params(which='minor', length=1.5, width=0.6)  # 设置次刻度样式

    ax.legend(loc='best', frameon=True,
              fancybox=True, shadow=False,
              edgecolor='gray', framealpha=0.8,
              borderpad=0.4, handlelength=1.5,
              handletextpad=0.5, borderaxespad=0.5)

    # 添加网格线（使用浅灰色，更细的线）
    ax.grid(True, linestyle='--', alpha=0.5, linewidth=0.5, which='both')
    ax.grid(which='minor', linestyle=':', alpha=0.3, linewidth=0.3)

    return date_str


# 为左上角子图添加数据
plot_embed(0, ax1)

# 为左下角子图添加数据
plot_embed(1, ax3)

plot_sim_flow(ax2, 12, 63, None)

# 为右下角子图添加数据
date_str = plot_sim_flow(ax4, 69, 370, None)
print(f"date: {date_str}")

# ==================== 调整边框颜色和线宽 ====================
# 为所有子图设置统一的边框样式
for ax in [ax1, ax2, ax3, ax4]:
    # 设置边框颜色为黑色，线宽为0.8
    for spine in ax.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(0.8)

    # 设置刻度线颜色为黑色
    ax.tick_params(axis='both', which='both', colors='black')

# ==================== 调整刻度线显示 ====================
# 左上和左下子图：完全隐藏刻度线（上面已经设置）
# 右上和右下子图：显示刻度线
# 右上子图隐藏x轴刻度线和标签
ax2.tick_params(axis='x', which='both', bottom=False)
# 右下子图显示x轴刻度线
ax4.tick_params(axis='x', which='both', direction='inout', length=4)

# 右上和右下子图显示右侧y轴刻度线
ax2.tick_params(axis='y', which='both', direction='inout', length=4)
ax4.tick_params(axis='y', which='both', direction='inout', length=4)

# ==================== 调整整体布局 ====================
# 调整布局使子图更紧凑，同时保持田字格边框
plt.tight_layout(pad=0.1, w_pad=0.0, h_pad=0.0)

# ==================== 保存目录设置 ====================
save_dir = "my/vis/pic/emb_plot/"  # 您的保存目录
# 如果目录不存在，则创建
os.makedirs(save_dir, exist_ok=True)

# 保存为PDF（IEEE通常推荐矢量格式）
pdf_path = os.path.join(save_dir, "emb_plot.pdf")
plt.savefig(pdf_path,
            format='pdf',
            dpi=300,
            bbox_inches='tight',
            pad_inches=0.01)  # 减小pad_inches使图片更紧凑

plt.close()
