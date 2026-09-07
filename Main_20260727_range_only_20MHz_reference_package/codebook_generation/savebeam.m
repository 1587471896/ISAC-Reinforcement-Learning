
clear; clc;

% 1) 读入. 增益140×141; 计数取前140行(去汇总行)
Gain  = readmatrix('单天线方向图原始数据.xlsx','Sheet','Sheet1','Range','B2:EL141');    % 140×141
Count = readmatrix('单天线方向图原始数据.xlsx','Sheet','Sheet1','Range','B145:EL284');  % 140×141


% 2) 列优先拉平 (MATLAB (:) 即列优先, 补零落在向量末尾)
g = Gain(:);
c = Count(:);

% 3) 去末尾连续补零 (中间0是真实数据,保留)
g = g(1:find(g~=0,1,'last'));
c = c(1:find(c~=0,1,'last'));
assert(numel(g)==numel(c), '两向量去零后长度应一致');

% 4) 按计数展开成长向量
long = repelem(g, c);
assert(numel(long)==360*181, '展开长度应为 360*181 = 65160');

% 5) 优先填行 reshape -> 行=垂直(181), 列=水平(360)
H = 360; V = 181;
M = reshape(long, H, V).';          % 181 × 360, 单位 dB

% 6) 角度轴
hor  = 0:H-1;     % 水平方位 0~359
vert = 0:V-1;     % 垂直俯仰 0~180
[HOR, VERT] = meshgrid(hor, vert);

% 7) 三维曲面图
figure('Position',[80 80 950 680]);
surf(HOR, VERT, M, 'EdgeColor','none');
colormap(jet); colorbar; shading interp;
xlabel('水平方位角 (deg)'); ylabel('垂直俯仰角 (deg)'); zlabel('增益 (dB)');
title('单天线波束方向图 (dB)');
view(-40, 45); grid on;

% 8) 保存为 .mat (供后续阵列方向图使用)
%   element_gain_dB : 181×360 单天线增益(dB)
%   az_deg          : 1×360  水平方位角 0~359
%   el_deg          : 1×181  垂直俯仰角 0~180
element_gain_dB = M;
az_deg = hor;
el_deg = vert;
save('single_element_gain.mat', 'element_gain_dB', 'az_deg', 'el_deg');