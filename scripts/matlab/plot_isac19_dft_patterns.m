%% 19站ISAC场景：16H x 8V 二维DFT码本方向图可视化
% 这个脚本用于观察当前 Python 环境中使用的二维DFT扫描波束方向图。
%
% 会画两种方向图：
% 1. 纯DFT阵列因子方向图：
%    对应代码里的 dft_beam_gain()，只考虑理想16H x 8V平面阵列的相干合成。
%    这个模型会有正常旁瓣，并且由于没有单元方向图，会出现明显前后向镜像。
%
% 2. 加简化单元方向图/背瓣抑制后的方向图：
%    在纯阵列因子外面乘一个简化的前向单元方向图，并给背向区域额外衰减。
%    这个更接近真实阵列雷达天线，但当前 Python 训练环境还没有默认加入这一项。
%
% 角度定义与 Python 保持一致：
% - azimuth_deg：方位角，当前扇区内通常看 [-60, 60] 度；
% - elevation_deg：俯仰角，目标在基站上方，所以通常看 [0, 60] 度；
% - 方向余弦：
%     u_h = cos(elevation) * sin(azimuth)
%     u_v = sin(elevation)
%
% MATLAB运行：
% 直接在 MATLAB 当前路径或脚本所在目录运行：
%     plot_isac19_dft_patterns

clear; close all; clc;

%% 阵列与码本参数
Nh = 16;                 % 水平方向阵元数，对应 16H
Nv = 8;                  % 垂直方向阵元数，对应 8V
N = Nh * Nv;             % 总阵元数，峰值阵列增益约为 128
d_lambda = 0.5;          % 阵元间距，以波长为单位，当前代码使用半波长

az_grid_deg = linspace(-60, 60, Nh);
el_grid_deg = linspace(0, 60, Nv);

%% 选择一个要观察的码本波束
% 你可以改这两个值，必须落在上面的码本网格附近。
% 例如：
%   beam_az_deg = 0;
%   beam_el_deg = 30;
%
% 如果你想观察更靠边的波束，可以试：
%   beam_az_deg = 60;
%   beam_el_deg = 0;
beam_az_deg = 0;
beam_el_deg = 0;

% 自动吸附到最近的码本方向，保证显示的是实际128码本中的一个波束。
[~, beam_az_idx] = min(abs(az_grid_deg - beam_az_deg));
[~, beam_el_idx] = min(abs(el_grid_deg - beam_el_deg));
beam_az_deg = az_grid_deg(beam_az_idx);
beam_el_deg = el_grid_deg(beam_el_idx);

fprintf('显示码本波束: azimuth = %.2f deg, elevation = %.2f deg\n', ...
    beam_az_deg, beam_el_deg);

%% 扫描角度网格
% front-view 用于看当前工作扇区，即目标通常出现的 [-60,60] x [0,60]。
front_az_deg = linspace(-60, 60, 241);
front_el_deg = linspace(0, 60, 161);
[AZ_front, EL_front] = meshgrid(front_az_deg, front_el_deg);

% full-view 用于观察前后向镜像和旁瓣，所以方位角扩大到 [-180,180]。
full_az_deg = linspace(-180, 180, 361);
full_el_deg = linspace(-80, 80, 241);
[AZ_full, EL_full] = meshgrid(full_az_deg, full_el_deg);

%% 计算两种方向图
G_front_array = dft_array_gain_db(AZ_front, EL_front, beam_az_deg, beam_el_deg, Nh, Nv, d_lambda);
G_full_array = dft_array_gain_db(AZ_full, EL_full, beam_az_deg, beam_el_deg, Nh, Nv, d_lambda);

% 简化真实阵列模型：阵列因子 + 单元方向图 + 背瓣抑制。
% 这个函数只是用于观察真实天线可能的前后差异，不代表当前训练环境已经使用它。
front_back_atten_db = 30;       % 背向额外衰减，常见工程近似可取 25~30 dB
element_power = 1.5;            % 前向单元方向图锐度，越大主瓣外衰减越明显
G_front_realistic = add_simple_element_pattern_db( ...
    G_front_array, AZ_front, EL_front, front_back_atten_db, element_power);
G_full_realistic = add_simple_element_pattern_db( ...
    G_full_array, AZ_full, EL_full, front_back_atten_db, element_power);

% 把 dB 方向图转换成三维空间方向图坐标。
% 这里用“幅度半径”而不是“功率半径”，视觉上更像常见天线方向图。
% dynamic_range_db 控制弱旁瓣是否显示出来，值越大显示的弱瓣越多。
dynamic_range_db = 45;
[X_full_array, Y_full_array, Z_full_array, R_full_array] = pattern_db_to_xyz( ...
    G_full_array, AZ_full, EL_full, dynamic_range_db);
[X_full_realistic, Y_full_realistic, Z_full_realistic, R_full_realistic] = pattern_db_to_xyz( ...
    G_full_realistic, AZ_full, EL_full, dynamic_range_db);

%% 图1：当前训练环境使用的纯DFT阵列因子，当前扇区3D方向图
figure('Name', 'Pure DFT Array Pattern - Sector View', 'Color', 'w');
surf(AZ_front, EL_front, G_front_array, 'EdgeColor', 'none');
xlabel('方位角 Azimuth (deg)');
ylabel('俯仰角 Elevation (deg)');
zlabel('归一化增益 (dB)');
title(sprintf('纯DFT阵列因子方向图，波束 (az %.1f°, el %.1f°)', beam_az_deg, beam_el_deg));
colormap turbo; colorbar; grid on;
view(45, 30);
zlim([-60, 0]);
caxis([-40, 0]);

%% 图2：当前训练环境使用的纯DFT阵列因子，完整方位观察前后瓣
figure('Name', 'Pure DFT Array Pattern - Full Azimuth View', 'Color', 'w');
surf(AZ_full, EL_full, G_full_array, 'EdgeColor', 'none');
xlabel('方位角 Azimuth (deg)');
ylabel('俯仰角 Elevation (deg)');
zlabel('归一化增益 (dB)');
title('纯DFT阵列因子方向图：完整方位视图，可观察前后向镜像');
colormap turbo; colorbar; grid on;
view(45, 30);
zlim([-60, 0]);
caxis([-40, 0]);

%% 图3：加入简化单元方向图和背瓣抑制后的方向图
figure('Name', 'DFT Pattern With Simple Element Pattern', 'Color', 'w');
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile;
surf(AZ_front, EL_front, G_front_realistic, 'EdgeColor', 'none');
xlabel('方位角 (deg)');
ylabel('俯仰角 (deg)');
zlabel('归一化增益 (dB)');
title('当前扇区：阵列因子 + 简化单元方向图');
colormap turbo; colorbar; grid on;
view(45, 30);
zlim([-60, 0]);
caxis([-40, 0]);

nexttile;
surf(AZ_full, EL_full, G_full_realistic, 'EdgeColor', 'none');
xlabel('方位角 (deg)');
ylabel('俯仰角 (deg)');
zlabel('归一化增益 (dB)');
title(sprintf('完整方位：背向额外衰减 %.0f dB', front_back_atten_db));
colormap turbo; colorbar; grid on;
view(45, 30);
zlim([-60, 0]);
caxis([-40, 0]);

%% 图4：真正的三维空间方向图，坐标轴为 x/y/z
% 这里不再把“方位角/俯仰角”当作平面坐标，而是把方向图画成空间中的瓣形。
% 坐标约定：
%   x：阵列正前方，也就是 azimuth = 0 deg, elevation = 0 deg；
%   y：水平方向左/右；
%   z：向上；
% 半径越长表示该方向增益越强。
figure('Name', '3D Spatial Radiation Patterns', 'Color', 'w');
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile;
surf(X_full_array, Y_full_array, Z_full_array, G_full_array, 'EdgeColor', 'none');
hold on;
draw_axis_arrows();
axis equal; grid on;
xlabel('x / 前向');
ylabel('y / 水平侧向');
zlabel('z / 向上');
title('纯DFT阵列因子：空间3D方向图');
colormap turbo; colorbar; caxis([-dynamic_range_db, 0]);
view(45, 25);
lighting gouraud; camlight headlight;

nexttile;
surf(X_full_realistic, Y_full_realistic, Z_full_realistic, G_full_realistic, 'EdgeColor', 'none');
hold on;
draw_axis_arrows();
axis equal; grid on;
xlabel('x / 前向');
ylabel('y / 水平侧向');
zlabel('z / 向上');
title('阵列因子 + 简化单元方向图：空间3D方向图');
colormap turbo; colorbar; caxis([-dynamic_range_db, 0]);
view(45, 25);
lighting gouraud; camlight headlight;

%% 图5：二维热力图，便于观察主瓣、旁瓣和背瓣位置
figure('Name', 'Pattern Heatmaps', 'Color', 'w');
tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile;
imagesc(front_az_deg, front_el_deg, G_front_array);
set(gca, 'YDir', 'normal');
xlabel('方位角 (deg)'); ylabel('俯仰角 (deg)');
title('纯DFT：当前扇区热力图');
colormap turbo; colorbar; caxis([-40, 0]);

nexttile;
imagesc(full_az_deg, full_el_deg, G_full_array);
set(gca, 'YDir', 'normal');
xlabel('方位角 (deg)'); ylabel('俯仰角 (deg)');
title('纯DFT：完整方位热力图');
colormap turbo; colorbar; caxis([-40, 0]);

nexttile;
imagesc(front_az_deg, front_el_deg, G_front_realistic);
set(gca, 'YDir', 'normal');
xlabel('方位角 (deg)'); ylabel('俯仰角 (deg)');
title('简化真实模型：当前扇区热力图');
colormap turbo; colorbar; caxis([-40, 0]);

nexttile;
imagesc(full_az_deg, full_el_deg, G_full_realistic);
set(gca, 'YDir', 'normal');
xlabel('方位角 (deg)'); ylabel('俯仰角 (deg)');
title('简化真实模型：完整方位热力图');
colormap turbo; colorbar; caxis([-40, 0]);

%% 打印方向图的一些数值特征
fprintf('\n数值检查：\n');
fprintf('纯DFT当前扇区最大值: %.2f dB\n', max(G_front_array(:)));
fprintf('纯DFT完整方位最大值: %.2f dB\n', max(G_full_array(:)));
fprintf('简化真实模型完整方位最大值: %.2f dB\n', max(G_full_realistic(:)));
fprintf('空间图动态范围: %.1f dB\n', dynamic_range_db);

%% 局部函数
function gain_db = dft_array_gain_db(az_deg, el_deg, beam_az_deg, beam_el_deg, Nh, Nv, d_lambda)
    % 这个函数复现 Python dft_beam_gain() 的核心公式：
    % gain = Nh*Nv * |AF_h|^2 * |AF_v|^2
    %
    % MATLAB sinc(x) = sin(pi*x)/(pi*x)
    % Python np.sinc(x) 也是 sin(pi*x)/(pi*x)
    % 因此这里可以直接使用 sinc。

    az = deg2rad(az_deg);
    el = deg2rad(el_deg);
    beam_az = deg2rad(beam_az_deg);
    beam_el = deg2rad(beam_el_deg);

    [beam_uh, beam_uv] = direction_cosines(beam_az, beam_el);
    [dir_uh, dir_uv] = direction_cosines(az, el);

    delta_h = dir_uh - beam_uh;
    delta_v = dir_uv - beam_uv;

    gain_h = (sinc(Nh * d_lambda * delta_h) ./ sinc(d_lambda * delta_h)).^2;
    gain_v = (sinc(Nv * d_lambda * delta_v) ./ sinc(d_lambda * delta_v)).^2;
    gain_linear = Nh * Nv .* gain_h .* gain_v;

    % 转成相对峰值dB，主瓣峰值为0 dB，方便看旁瓣。
    gain_db = 10 * log10(max(gain_linear, 1e-12) ./ (Nh * Nv));
end

function [u_h, u_v] = direction_cosines(az, el)
    % 与 Python 代码完全一致的方向余弦定义。
    u_h = cos(el) .* sin(az);
    u_v = sin(el);
end

function [x, y, z, radius] = pattern_db_to_xyz(gain_db, az_deg, el_deg, dynamic_range_db)
    % 把“角度 + 增益”转换成空间中的三维瓣形。
    %
    % gain_db 是相对最大值的dB，最大点为0 dB。
    % 为了避免极弱方向挤在原点看不清，这里把低于 -dynamic_range_db 的部分截断。
    % 半径采用幅度比例：
    %     radius = 10^(gain_db / 20)
    % 如果希望用功率比例，可以改成 10^(gain_db / 10)，但图会更尖、更难看清旁瓣。

    gain_clipped_db = max(gain_db, -dynamic_range_db);
    radius = 10 .^ (gain_clipped_db / 20);

    az = deg2rad(az_deg);
    el = deg2rad(el_deg);

    x = radius .* cos(el) .* cos(az);
    y = radius .* cos(el) .* sin(az);
    z = radius .* sin(el);
end

function draw_axis_arrows()
    % 给空间图加三个方向箭头，帮助判断主瓣和背瓣指向。
    quiver3(0, 0, 0, 1.15, 0, 0, 'k', 'LineWidth', 1.4, 'MaxHeadSize', 0.3);
    quiver3(0, 0, 0, 0, 1.15, 0, 'k', 'LineWidth', 1.4, 'MaxHeadSize', 0.3);
    quiver3(0, 0, 0, 0, 0, 1.15, 'k', 'LineWidth', 1.4, 'MaxHeadSize', 0.3);
    text(1.22, 0, 0, 'x/front', 'FontWeight', 'bold');
    text(0, 1.22, 0, 'y', 'FontWeight', 'bold');
    text(0, 0, 1.22, 'z/up', 'FontWeight', 'bold');
end

function gain_db = add_simple_element_pattern_db(array_gain_db, az_deg, el_deg, back_atten_db, element_power)
    % 简化单元方向图：
    % - 前向区域：用 cos(az)^p * cos(el)^p 近似单元方向性；
    % - 背向区域：额外施加 back_atten_db 衰减；
    % - 这个模型用于直观展示“真实阵列不会像纯阵列因子那样前后完全对称”。

    az = deg2rad(az_deg);
    el = deg2rad(el_deg);

    front_weight = max(cos(az), 0) .^ element_power .* max(cos(el), 0) .^ element_power;
    element_gain_db = 10 * log10(max(front_weight, 1e-6));

    is_back = abs(az_deg) > 90;
    element_gain_db(is_back) = element_gain_db(is_back) - back_atten_db;

    gain_db = array_gain_db + element_gain_db;
    gain_db = gain_db - max(gain_db(:));
end
