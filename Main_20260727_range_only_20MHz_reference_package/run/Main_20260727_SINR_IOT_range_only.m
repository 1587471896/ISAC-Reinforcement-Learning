function Main_20260727_SINR_IOT_range_only()
% Main_20260727_SINR_IOT_range_only
%
% Range-only dimension-ablation experiment for independent per-BS slot
% orders. Relative Doppler offsets do not suppress interfering paths.
% M_pulse, receiver-noise normalization, and every other parameter remain
% unchanged so the result isolates the rejection supplied by Doppler
% processing in Main_20260725_SINR_IOT_wiener_noise.
%
% - Target positions and velocities are generated once and reused.
% - Every MC realization gives every BS an independent permutation of the
%   same ideal 149-beam DFT codebook.
% - A BS uses its own slot order for both transmission and reception.
% - Independent fixed element/channel errors alter each BS angle response.
% - Azimuth/elevation Tx and Rx beam gains are both retained.
% - The LFM matched response and Wiener leakage retain range offsets only.
% - Receiver noise density is configurable in dBm/MHz.
% - Each target keeps its maximum SINR over covering receivers and slots.
%   IoT = 10*log10(I/N_thermal) is read from that same detection cell.
% - Fifty MC realizations quantify schedule sensitivity through SINR5 and
%   IoT95 trajectories. Their MC means compare BS/target-count effects.
% - No target-level SINR or IoT CDF figures are generated in this version.

close all; clc;

cfg = default_cfg_multibs_sector1_sweep();
cfg = apply_env_overrides_multibs_sector1(cfg);
if exist(cfg.fig_output_dir, 'dir') ~= 7
    mkdir(cfg.fig_output_dir);
end

fprintf('\n===== Range-only independent per-BS slot-order Monte Carlo =====\n');
fprintf('N_MC=%d, N_BS_set=%s, Ntarget_set=%s\n', ...
    cfg.N_MC, mat2str(cfg.N_BS_set), mat2str(cfg.Ntarget_set));
fprintf(['Processing dimensions: range + azimuth/elevation Tx/Rx gains; ' ...
    'Doppler rejection disabled. B = %.1f MHz.\n'], cfg.B / 1e6);
fprintf(['M_pulse=%d and the original slow-time noise normalization are ' ...
    'retained for a controlled Doppler-dimension ablation.\n'], cfg.M_pulse);
fprintf(['Target disk radius = %.1f m; selection requires sector angles ' ...
    'and range >= %.1f m.\n'], cfg.target_scatter_radius_m, cfg.exclusion_range_m);
if strcmpi(cfg.mc_noise_profile, 'no_noise')
    fprintf('Active noise power is zero; reported no-noise SINR is S/I.\n');
else
    fprintf(['Receiver noise density = %.2f dBm/MHz; in-band power = ' ...
        '%.3e W; unit-norm RD-output N = %.3e W (%.2f dBW).\n'], ...
        cfg.noise_psd_dBm_per_MHz, cfg.receiver_noise_power_in_band_W, ...
        cfg.unit_norm_noise_power_after_filter_W, ...
        pow2db_safe(cfg.unit_norm_noise_power_after_filter_W));
end
fprintf(['Fixed spatial errors (1 sigma): element %.1f dB / %.1f deg; ' ...
    'channel %.1f dB / %.1f deg.\n'], ...
    cfg.element_amp_sigma_dB, cfg.element_phase_sigma_deg, ...
    cfg.channel_amp_sigma_dB, cfg.channel_phase_sigma_deg);
fprintf(['Wiener phase-noise increment variance: Tx %.1e, Rx %.1e ' ...
    'rad^2/sample.\n'], cfg.wiener_tx_increment_variance, ...
    cfg.wiener_rx_increment_variance);

BS_all = make_hex19_bs(cfg.bs_spacing_m, cfg.bs_height_m);
BS_all = BS_all(:,1:max(cfg.N_BS_set));
p_center = BS_all(:,1);

rng(cfg.target_rng_seed, 'twister');
Ntarget_max = max(cfg.Ntarget_set);
[pT_all, vT_all] = generate_targets_in_reference_circle( ...
    Ntarget_max, p_center, cfg.target_scatter_radius_m, cfg.target_height_m, cfg);

beams = load_filtered_dft_codebook(cfg);
if isempty(beams.W)
    error('No beam is selected for the configured sector.');
end
W_codebook = beams.W;
codebook_norm2 = sum(abs(W_codebook).^2,1);
N_filtered_beam = size(W_codebook,2);
T_slot = N_filtered_beam;
if isfinite(cfg.max_slot_to_run)
    T_slot = min(T_slot, cfg.max_slot_to_run);
end
fprintf('Filtered DFT codebook = %d / 512 beams; slots per MC = %d\n', ...
    N_filtered_beam, T_slot);
fprintf('Ideal codebook ||w||^2 range %.4f to %.4f.\n', ...
    min(codebook_norm2), max(codebook_norm2));

slot_order = generate_independent_slot_orders( ...
    N_filtered_beam, T_slot, max(cfg.N_BS_set), cfg.N_MC, cfg.schedule_rng_seed);
filtered_dft_keep = beams.original_index; %#ok<NASGU>
save(fullfile(cfg.fig_output_dir, 'mc_slot_orders.mat'), ...
    'slot_order', 'filtered_dft_keep', 'codebook_norm2', '-v7.3');

selected_max = select_targets_for_any_bs_sector(pT_all, BS_all, cfg);
plot_multibs_sector_scene(BS_all, p_center, pT_all, selected_max, cfg);

cfg_s = apply_impairment_profile(cfg, cfg.mc_noise_profile);
fprintf('Scenario: %s.\n', cfg.mc_noise_label);
fprintf('Every BS has an independent slot order in every MC.\n');
fprintf(['Targets, fixed spatial-error realizations, and Wiener phase-noise ' ...
    'realizations are fixed across slot-order MC runs.\n']);
fprintf(['With one BS and a complete codebook scan, permutation alone leaves the ' ...
    'best-over-slot result unchanged; schedule sensitivity is expected for multi-BS cases.\n']);
cfg_hw = cfg_s;
cfg_hw.N_BS = max(cfg.N_BS_set);
hw_all = build_hardware_impairments(cfg_hw);
wiener_all = build_wiener_phase_noise(cfg_hw);

Nbs_case = numel(cfg.N_BS_set);
Ntar_case = numel(cfg.Ntarget_set);
N_MC = cfg.N_MC;
SINR5 = nan(Nbs_case, Ntar_case, N_MC);
SINR50 = nan(Nbs_case, Ntar_case, N_MC);
IoT50 = nan(Nbs_case, Ntar_case, N_MC);
IoT95 = nan(Nbs_case, Ntar_case, N_MC);
N_selected = zeros(Nbs_case, Ntar_case);

for ibs = 1:Nbs_case
    Nbs = cfg.N_BS_set(ibs);
    BS = BS_all(:,1:Nbs);
    cfg_s.N_BS = Nbs;
    hw = subset_hardware_impairments(hw_all,Nbs);
    wiener = subset_wiener_phase_noise(wiener_all,Nbs);
    rx_noise_gain_codebook = compute_receive_noise_gain_codebook( ...
        W_codebook, hw);
    fprintf(['Hardware realization for N_BS=%d: receive-noise gain range ' ...
        '%.4f to %.4f; Wiener coherent-power range %.4f to %.4f.\n'], ...
        Nbs, min(rx_noise_gain_codebook(:)), max(rx_noise_gain_codebook(:)), ...
        min(abs(wiener.mu(:)).^2), max(abs(wiener.mu(:)).^2));

    for it = 1:Ntar_case
        Ntar = cfg.Ntarget_set(it);
        pT = pT_all(:,1:Ntar);
        vT = vT_all(:,1:Ntar);
        case_timer = tic;

        selected_mask = false(Ntar,1);
        best_sinr_all = -inf(Ntar, N_MC);
        best_parts_all = zeros(Ntar, 6, N_MC);

        fprintf('\n--- N_BS=%d, N_target=%d ---\n', Nbs, Ntar);
        for obs = 1:Nbs
            active_idx = select_targets_for_station_sector(pT, BS(:,obs), cfg_s);
            selected_mask(active_idx) = true;
            if isempty(active_idx)
                continue;
            end

            paths = build_all_paths(BS, obs, pT, vT, cfg_s);
            rd_cache = precompute_rd_cache(paths, active_idx, cfg_s, wiener);
            gain_cache = compute_path_codebook_gain_cache( ...
                paths, W_codebook, hw, cfg_s);

            for imc = 1:N_MC
                order_this_mc = slot_order(:,1:Nbs,imc);
                [angle_cache, rx_noise_gain_slot] = apply_independent_slot_orders( ...
                    paths, gain_cache, order_this_mc, obs, ...
                    rx_noise_gain_codebook);
                [best_sinr_obs, best_parts_obs] = compute_best_slot_sinr( ...
                    paths, rd_cache, angle_cache, active_idx, cfg_s, ...
                    rx_noise_gain_slot);

                upd = best_sinr_obs > best_sinr_all(active_idx,imc);
                if any(upd)
                    upd_idx = active_idx(upd);
                    best_sinr_all(upd_idx,imc) = best_sinr_obs(upd);
                    best_parts_all(upd_idx,:,imc) = best_parts_obs(upd,:);
                end
            end
            fprintf('  receiver %d/%d complete, active targets=%d\n', ...
                obs, Nbs, numel(active_idx));
        end

        selected_idx = find(selected_mask);
        N_selected(ibs,it) = numel(selected_idx);
        for imc = 1:N_MC
            valid_idx = selected_idx(isfinite(best_sinr_all(selected_idx,imc)));
            best_sinr = best_sinr_all(valid_idx,imc);
            best_parts = best_parts_all(valid_idx,:,imc);

            sinr_dB = pow2db_safe(best_sinr);
            if cfg_s.noise_power_after_filter_W > 0
                iot_ratio = best_parts(:,2) ./ max(best_parts(:,6),realmin);
                iot_dB = 10*log10(max(iot_ratio, 10^(cfg_s.iot_floor_dB/10)));
            else
                iot_dB = [];
            end

            SINR5(ibs,it,imc) = prctile(sinr_dB, 5);
            SINR50(ibs,it,imc) = prctile(sinr_dB, 50);
            if ~isempty(iot_dB)
                IoT50(ibs,it,imc) = prctile(iot_dB, 50);
                IoT95(ibs,it,imc) = prctile(iot_dB, 95);
            end
        end

        sinr5_case = squeeze(SINR5(ibs,it,:));
        if cfg_s.noise_power_after_filter_W > 0
            iot95_case = squeeze(IoT95(ibs,it,:));
            fprintf(['  selected=%d; SINR5 min/max = %.2f / %.2f dB; ' ...
                'IoT95 min/max = %.2f / %.2f dB; elapsed %.1f s\n'], ...
                N_selected(ibs,it), min(sinr5_case), max(sinr5_case), ...
                min(iot95_case), max(iot95_case), toc(case_timer));
        else
            fprintf(['  selected=%d; no-noise SINR5 (=S/I) min/max = ' ...
                '%.2f / %.2f dB; elapsed %.1f s\n'], N_selected(ibs,it), ...
                min(sinr5_case), max(sinr5_case), toc(case_timer));
        end
    end
end

[best_mc, worst_mc] = select_best_worst_mc(SINR5);
[MC_TABLE, RANGE_TABLE] = build_mc_summary_tables( ...
    cfg, N_selected, SINR5, SINR50, IoT50, IoT95, best_mc, worst_mc);
[AVERAGE_TABLE, SINR5_mean, SINR5_std, IoT95_mean, IoT95_std] = ...
    build_mc_average_summary(cfg, N_selected, SINR5, IoT95);
writetable(MC_TABLE, fullfile(cfg.fig_output_dir, 'mc_metrics.csv'));
writetable(RANGE_TABLE, fullfile(cfg.fig_output_dir, 'mc_best_worst_summary.csv'));
writetable(AVERAGE_TABLE, fullfile(cfg.fig_output_dir, 'mc_average_summary.csv'));

plot_mc_metric_grid(SINR5, best_mc, worst_mc, cfg, ...
    'SINR5 / dB', [cfg.mc_noise_label ': SINR5 across independent slot-order MC realizations'], ...
    'mc_sinr5_all_cases');
if cfg_s.noise_power_after_filter_W > 0
    plot_mc_metric_grid(IoT95, best_mc, worst_mc, cfg, ...
        'IoT95 / dB', [cfg.mc_noise_label ': IoT95 across MC realizations ' ...
        '(markers follow SINR5-selected schedules)'], 'mc_iot95_all_cases');
end
plot_mc_average_bar(SINR5_mean, SINR5_std, cfg, ...
    'mean_{MC}(SINR5) / dB', ...
    sprintf('%d-MC mean of each realization''s SINR 5th percentile',cfg.N_MC), ...
    'mc_mean_sinr5_by_bs_target');
plot_mc_average_bar(IoT95_mean, IoT95_std, cfg, ...
    'mean_{MC}(IoT95) / dB', ...
    sprintf('%d-MC mean of each realization''s IoT 95th percentile',cfg.N_MC), ...
    'mc_mean_iot95_by_bs_target');

save(fullfile(cfg.fig_output_dir, 'mc_aggregate_metrics.mat'), ...
    'SINR5', 'SINR50', 'IoT50', 'IoT95', ...
    'SINR5_mean', 'SINR5_std', 'IoT95_mean', 'IoT95_std', ...
    'best_mc', 'worst_mc', 'N_selected', '-v7.3');
save(fullfile(cfg.fig_output_dir, 'mc_fixed_scene.mat'), ...
    'pT_all', 'vT_all', 'BS_all', 'cfg', '-v7.3');

fprintf('\n===== %d-MC average summary =====\n',cfg.N_MC);
disp(AVERAGE_TABLE);
fprintf('\n===== Best/worst schedule range summary =====\n');
disp(RANGE_TABLE);
fprintf('Done. Results saved in: %s\n', cfg.fig_output_dir);
end

%% Configuration
function cfg = default_cfg_multibs_sector1_sweep()
cfg.c = 3e8;
cfg.fc = 26e9;
cfg.lambda = cfg.c / cfg.fc;

cfg.N_BS_set = [1 7 19];
cfg.Ntarget_set = [183 548 1095];
cfg.N_BS = max(cfg.N_BS_set);
cfg.N_MC = 50;
cfg.target_rng_seed = 20260715;
cfg.schedule_rng_seed = 20260716;
cfg.mc_noise_profile = 'range_only_20260727';
cfg.mc_noise_label = ['Range-only ablation: fixed element/channel errors + ' ...
    'Wiener phase noise + receiver noise'];
cfg.processing_dimension_mode = 'range_azimuth_elevation_no_doppler';
cfg.bs_spacing_m = 1200;
cfg.bs_height_m = 25;
cfg.target_height_m = cfg.bs_height_m + 100;
cfg.target_scatter_radius_m = 2400;

cfg.sector_phi_min_deg = 30;
cfg.sector_phi_max_deg = 150;
cfg.sector_theta_min_deg = 90;
cfg.sector_theta_max_deg = 130;
cfg.sec_bias_rad = 0;
cfg.target_speed_std_mps = 8;
cfg.target_radial_speed_max_mps = 20;

cfg.Nh = 32;
cfg.Nv = 16;
cfg.N_ant = cfg.Nh * cfg.Nv;
cfg.elem_spacing_lambda = 0.5;
cfg.codebook_file = fullfile(fileparts(mfilename('fullpath')), ...
    'beam_codebook_filtered.mat');
cfg.element_pattern_file = fullfile(fileparts(mfilename('fullpath')), ...
    'single_element_gain.mat');
cfg.max_slot_to_run = inf;

% cfg.B = 400e6;
cfg.B = 20e6;
cfg.T_chirp = 2e-6;
cfg.K = cfg.B / cfg.T_chirp;
cfg.exclusion_range_m = cfg.c * cfg.T_chirp / 2;
cfg.L_fast = 256;
cfg.M_pulse = 32;          % 32 or 64
cfg.PRI = 625e-6;

cfg.Ptx_W = 1;
cfg.tx_power_gain_dB = 40;     % independent transmit power-chain gain
cfg.RCS = 0.01;                % -20 dBsm
cfg.direct_path_extra_loss = 1;
cfg.bistatic_path_extra_loss = 1;
cfg.self_path_extra_loss = 1;
cfg.noise_power_after_filter_W = 0;

cfg.element_amp_sigma_dB = 2;
cfg.element_phase_sigma_deg = 20;
cfg.channel_amp_sigma_dB = 3;
cfg.channel_phase_sigma_deg = 30;
cfg.spatial_error_seed = 20260725;

cfg.wiener_tx_increment_variance = 1e-4;
cfg.wiener_rx_increment_variance = 1e-6;
cfg.wiener_phase_seed = 20260726;

cfg.noise_psd_dBm_per_MHz = -105;
cfg.noise_enabled = true;
cfg = update_noise_budget_from_psd(cfg);

cfg.path_phase_mode = 'propagation';
cfg.pattern_compare_slot = 1;
cfg.pattern_phi_grid_deg = 0:2:358;
cfg.pattern_theta_grid_deg = 80:1:140;
cfg.ambiguity_range_axis_m = -30:0.05:30;
cfg.ambiguity_velocity_axis_mps = -120:0.2:120;
cfg.ambiguity_thermal_floor_dB = -55;
cfg.ambiguity_noise_texture_seed = 20260715;
cfg.iot_floor_dB = -200;       % display/statistics floor for exactly zero I
cfg.fig_output_dir = 'fig_Main_20260727_SINR_IOT_range_only_20MHz';
cfg.save_fig = true;
end

function cfg = apply_env_overrides_multibs_sector1(cfg)
cfg.N_BS_set = env_numvec('CODEX_N_BS_SET', cfg.N_BS_set);
cfg.Ntarget_set = env_numvec('CODEX_NTAR_SET', cfg.Ntarget_set);
cfg.N_BS = max(cfg.N_BS_set);
cfg.N_MC = round(env_num('CODEX_N_MC', cfg.N_MC));
cfg.target_rng_seed = round(env_num('CODEX_TARGET_RNG_SEED', cfg.target_rng_seed));
cfg.schedule_rng_seed = round(env_num('CODEX_SCHEDULE_RNG_SEED', cfg.schedule_rng_seed));
cfg.target_scatter_radius_m = env_num('CODEX_TARGET_SCATTER_RADIUS_M', cfg.target_scatter_radius_m);
cfg.max_slot_to_run = env_num('CODEX_MAX_SLOT_TO_RUN', cfg.max_slot_to_run);
cfg.B = env_num('CODEX_B_HZ', cfg.B);
cfg.K = cfg.B / cfg.T_chirp;
cfg.M_pulse = env_num('CODEX_M_PULSE', cfg.M_pulse);
cfg.PRI = env_num('CODEX_PRI_S', cfg.PRI);
cfg.noise_psd_dBm_per_MHz = env_num( ...
    'CODEX_NOISE_PSD_DBM_PER_MHZ', cfg.noise_psd_dBm_per_MHz);
cfg.noise_enabled = logical(env_num('CODEX_NOISE_ENABLED', double(cfg.noise_enabled)));
cfg.element_amp_sigma_dB = env_num( ...
    'CODEX_ELEMENT_AMP_SIGMA_DB', cfg.element_amp_sigma_dB);
cfg.element_phase_sigma_deg = env_num( ...
    'CODEX_ELEMENT_PHASE_SIGMA_DEG', cfg.element_phase_sigma_deg);
cfg.channel_amp_sigma_dB = env_num( ...
    'CODEX_CHANNEL_AMP_SIGMA_DB', cfg.channel_amp_sigma_dB);
cfg.channel_phase_sigma_deg = env_num( ...
    'CODEX_CHANNEL_PHASE_SIGMA_DEG', cfg.channel_phase_sigma_deg);
cfg.wiener_tx_increment_variance = env_num( ...
    'CODEX_WIENER_TX_VARIANCE', cfg.wiener_tx_increment_variance);
cfg.wiener_rx_increment_variance = env_num( ...
    'CODEX_WIENER_RX_VARIANCE', cfg.wiener_rx_increment_variance);
cfg = update_noise_budget_from_psd(cfg);
cfg.tx_power_gain_dB = env_num('CODEX_TX_POWER_GAIN_DB', cfg.tx_power_gain_dB);
cfg.pattern_compare_slot = round(env_num('CODEX_PATTERN_COMPARE_SLOT', cfg.pattern_compare_slot));
tmp = getenv('CODEX_PATH_PHASE_MODE');
if ~isempty(tmp), cfg.path_phase_mode = char(tmp); end
tmp = getenv('CODEX_FIG_OUTPUT_DIR');
if ~isempty(tmp), cfg.fig_output_dir = char(tmp); end
tmp = getenv('CODEX_BEAM_CODEBOOK_FILE');
if ~isempty(tmp), cfg.codebook_file = char(tmp); end
tmp = getenv('CODEX_ELEMENT_PATTERN_FILE');
if ~isempty(tmp), cfg.element_pattern_file = char(tmp); end
cfg.ambiguity_noise_texture_seed = round(env_num( ...
    'CODEX_AMBIGUITY_NOISE_TEXTURE_SEED', cfg.ambiguity_noise_texture_seed));
end

function cfg = update_noise_budget_from_psd(cfg)
noise_dBm = cfg.noise_psd_dBm_per_MHz + 10*log10(cfg.B / 1e6);
cfg.receiver_noise_power_in_band_W = 10.^((noise_dBm - 30) / 10);
cfg.fast_time_processing_gain = cfg.B * cfg.T_chirp;
cfg.slow_time_processing_gain = cfg.M_pulse;
cfg.total_noise_processing_gain = ...
    cfg.fast_time_processing_gain * cfg.slow_time_processing_gain;
cfg.unit_norm_noise_power_after_filter_W = ...
    cfg.receiver_noise_power_in_band_W / cfg.total_noise_processing_gain;
if ~cfg.noise_enabled
    cfg.unit_norm_noise_power_after_filter_W = 0;
end
end

function cfg = apply_impairment_profile(cfg, profile)
cfg.noise_power_after_filter_W = 0;

switch lower(profile)
    case 'no_noise'
        % Spatial errors and Wiener phase noise remain active. Only the
        % additive receiver-noise term is disabled for an S/I check.
    case {'confirmed_20260725','range_only_20260727'}
        cfg.noise_power_after_filter_W = ...
            cfg.unit_norm_noise_power_after_filter_W;
    otherwise
        error('Unknown impairment profile: %s', profile);
end
end

function v = env_num(name, default_value)
txt = getenv(name);
if isempty(txt)
    v = default_value;
else
    v = str2double(txt);
end
end

function v = env_numvec(name, default_value)
txt = getenv(name);
if isempty(txt)
    v = default_value;
else
    v = str2num(txt); %#ok<ST2NM>
end
end

function slot_order = generate_independent_slot_orders(Nbeam, T_slot, Nbs, N_MC, seed)
if N_MC < 1 || Nbs < 1 || T_slot < 1 || T_slot > Nbeam
    error('Invalid MC, BS, or slot count for slot-order generation.');
end
state = rng;
cleanup = onCleanup(@() rng(state)); %#ok<NASGU>
rng(seed, 'twister');
slot_order = zeros(T_slot, Nbs, N_MC, 'uint16');
for imc = 1:N_MC
    for ibs = 1:Nbs
        slot_order(:,ibs,imc) = uint16(randperm(Nbeam, T_slot).');
    end
end
end

%% Scene and codebook
function BS = make_hex19_bs(d, h)
axial = [];
for q = -2:2
    for r = -2:2
        s = -q-r;
        if max(abs([q r s])) <= 2
            axial = [axial; q r]; %#ok<AGROW>
        end
    end
end
xy = zeros(size(axial,1),2);
for i = 1:size(axial,1)
    q = axial(i,1);
    r = axial(i,2);
    xy(i,1) = d * (q + r/2);
    xy(i,2) = d * (sqrt(3)/2 * r);
end
[~,ord] = sortrows([vecnorm(xy,2,2), atan2(xy(:,2),xy(:,1))], [1 2]);
xy = xy(ord,:);
BS = [xy.'; h*ones(1,size(xy,1))];
end

function [pT, vT] = generate_targets_in_reference_circle(Ntarget, pO, radius_m, height_m, cfg)
rho = radius_m * sqrt(rand(Ntarget,1));
ang = 2*pi*rand(Ntarget,1);
pT = [pO(1) + rho.*cos(ang), pO(2) + rho.*sin(ang), height_m*ones(Ntarget,1)].';
vT = cfg.target_speed_std_mps * randn(3,Ntarget);
vT(3,:) = 0;
for k = 1:Ntarget
    u = unit_vec(pT(:,k) - pO);
    vr = dot(vT(:,k), u);
    if abs(vr) > cfg.target_radial_speed_max_mps
        vT(:,k) = vT(:,k) - (vr - sign(vr)*cfg.target_radial_speed_max_mps)*u;
    end
end
end

function selected_idx = select_targets_for_any_bs_sector(pT, BS, cfg)
mask = false(size(pT,2), 1);
for obs = 1:size(BS,2)
    active_idx = select_targets_for_station_sector(pT, BS(:,obs), cfg);
    mask(active_idx) = true;
end
selected_idx = find(mask);
end

function active_idx = select_targets_for_station_sector(pT, pO, cfg)
N = size(pT,2);
mask = false(N,1);
for k = 1:N
    [phi, theta, R] = local_phi_theta_range(pT(:,k), pO, cfg.sec_bias_rad);
    mask(k) = R >= cfg.exclusion_range_m && ...
        phi >= cfg.sector_phi_min_deg && phi <= cfg.sector_phi_max_deg && ...
        theta >= cfg.sector_theta_min_deg && theta <= cfg.sector_theta_max_deg;
end
active_idx = find(mask);
end

function [phi, theta, R] = local_phi_theta_range(point, origin, sec_bias_rad)
v = point(:) - origin(:);
R = norm(v);
az = atan2(v(2), v(1));
el = atan2(v(3), hypot(v(1),v(2)));
local_az = mod(az - sec_bias_rad + pi, 2*pi) - pi;
phi = mod(90 + rad2deg(local_az), 360);
theta = 90 + rad2deg(el);
end

function beams = load_filtered_dft_codebook(cfg)
if cfg.Nh ~= 32 || cfg.Nv ~= 16
    error('The filtered DFT codebook requires a 32-by-16 array.');
end
if exist(cfg.codebook_file, 'file') ~= 2
    error('Filtered DFT codebook not found: %s', cfg.codebook_file);
end
S = load(cfg.codebook_file, 'keep');
keep = round(S.keep(:).');
if isempty(keep) || any(keep < 1 | keep > 512) || numel(unique(keep)) ~= numel(keep)
    error('Variable keep in the filtered codebook is not a valid subset of 1:512.');
end

W = complex(zeros(cfg.N_ant, numel(keep)));
dft_index = zeros(numel(keep), 4);
label = cell(1, numel(keep));
for ib = 1:numel(keep)
    k = keep(ib) - 1;
    p = floor(k / 32);
    q = floor(mod(k, 32) / 4);
    mh = floor(mod(k, 4) / 2);
    mv = mod(k, 2);

    wsubH = exp(-1j * 2*pi * p * (0:15) / 16);
    wsubV = exp(-1j * 2*pi * q * (0:7) / 8);
    wH = [wsubH, (-1)^mh * wsubH];
    wV = [wsubV, (-1)^mv * wsubV];
    W(:,ib) = conj(kron(wH(:), wV(:))) / sqrt(cfg.N_ant);
    dft_index(ib,:) = [p, q, mh, mv];
    label{ib} = sprintf('DFT-k%d-p%d-q%d-mh%d-mv%d', k, p, q, mh, mv);
end
beams.W = W;
beams.label = label;
beams.original_index = keep;
beams.dft_index = dft_index;
end

function a = steering_vec(phi_deg, theta_deg, cfg)
a = steering_mat(phi_deg, theta_deg, cfg);
end

function A = steering_mat(phi_deg, theta_deg, cfg)
% Vectorised steering vectors: one column per requested direction.
phi = deg2rad(phi_deg(:).');
theta = deg2rad(theta_deg(:).');
u = sin(theta) .* sin(phi - pi/2);
v = -cos(theta);
[XH, XV] = element_grid(cfg);
A = exp(1j*2*pi*(XH*u + XV*v));
end

function [XH, XV] = element_grid(cfg)
% Element coordinates are fixed for the whole run: build them once.
persistent xh_cache xv_cache key_cache
key = [cfg.Nh, cfg.Nv, cfg.elem_spacing_lambda];
if isempty(key_cache) || ~isequal(key, key_cache)
    xh = (0:cfg.Nh-1) * cfg.elem_spacing_lambda;
    xv = (0:cfg.Nv-1) * cfg.elem_spacing_lambda;
    [XHm, XVm] = meshgrid(xh, xv);
    xh_cache = XHm(:);
    xv_cache = XVm(:);
    key_cache = key;
end
XH = xh_cache;
XV = xv_cache;
end

function plot_multibs_sector_scene(BS, p_center, pT, selected_idx, cfg)
if ~cfg.save_fig, return; end
figure('Color','w','Position',[80 80 900 760]); hold on; grid on; axis equal;
th = linspace(0, 2*pi, 360);
plot(p_center(1) + cfg.target_scatter_radius_m*cos(th), ...
    p_center(2) + cfg.target_scatter_radius_m*sin(th), 'k:', 'LineWidth', 1.1);
phi_grid = linspace(cfg.sector_phi_min_deg, cfg.sector_phi_max_deg, 160);
az_grid = deg2rad(phi_grid - 90) + cfg.sec_bias_rad;
for b = 1:size(BS,2)
    x_sector = [BS(1,b), BS(1,b) + cfg.target_scatter_radius_m*cos(az_grid), BS(1,b)];
    y_sector = [BS(2,b), BS(2,b) + cfg.target_scatter_radius_m*sin(az_grid), BS(2,b)];
    patch(x_sector, y_sector, [0.86 0.93 1.0], 'EdgeColor',[0.2 0.4 0.7], ...
        'FaceAlpha',0.055, 'LineWidth',0.6, 'HandleVisibility','off');
end
inactive = true(1,size(pT,2));
inactive(selected_idx) = false;
plot(pT(1,inactive), pT(2,inactive), '.', 'Color',[0.72 0.72 0.72], 'MarkerSize',6);
plot(pT(1,selected_idx), pT(2,selected_idx), 'b.', 'MarkerSize',7);
plot(BS(1,:), BS(2,:), 'ks', 'MarkerFaceColor','y', 'MarkerSize',8);
plot(p_center(1), p_center(2), 'rp', 'MarkerFaceColor','r', 'MarkerSize',14);
for b = 1:size(BS,2)
    text(BS(1,b)+40, BS(2,b)+40, sprintf('BS%d', b), 'FontSize',8);
end
xlabel('x / m'); ylabel('y / m');
title(sprintf('Multi-BS sector-1 scene: targets in R<=%.0f m, selected=%d/%d', ...
    cfg.target_scatter_radius_m, numel(selected_idx), size(pT,2)));
legend({'Target disk','Unselected targets','Selected by at least one BS','BS','Center BS'}, ...
    'Location','bestoutside');
save_current_figure(cfg.fig_output_dir, 'scene_multibs_sector1', cfg);
end

function plot_beam_impairment_comparison(w_slot, beams, cfg, scenario)
if ~cfg.save_fig, return; end
state0 = rng;
cleanup = onCleanup(@() rng(state0));

slot = cfg.pattern_compare_slot;
dft_k = beams.original_index(slot) - 1;
dft_tuple = beams.dft_index(slot,:);

phi_grid = cfg.pattern_phi_grid_deg;
theta_grid = cfg.pattern_theta_grid_deg;
[PHI_grid, THETA_grid] = meshgrid(phi_grid, theta_grid);
element_field_grid = reshape(element_field_gain( ...
    PHI_grid(:), THETA_grid(:), cfg), size(PHI_grid));
PAT = cell(numel(scenario), 1);
for iscn = 1:numel(scenario)
    cfg_s = scenario(iscn).cfg;
    cfg_s.N_BS = max(cfg.N_BS_set);
    hw = build_hardware_impairments(cfg_s);
    P = zeros(numel(theta_grid), numel(phi_grid));
    for ip = 1:numel(phi_grid)
        for it = 1:numel(theta_grid)
            a = steering_vec(phi_grid(ip), theta_grid(it), cfg_s);
            elem_field = element_field_grid(it, ip);
            Gtx = elem_field .* ((conj(a) .* hw.tx_array_eta_self(:,1)).' * w_slot);
            Grx = elem_field .* (w_slot' * (hw.rx_array_eta(:,1) .* a));
            P(it, ip) = abs(Gtx .* Grx).^2;
        end
    end
    PAT{iscn} = P;
end

ref_peak = max(PAT{1}(:));
ref_peak_dB = pow2db_safe(ref_peak);
[peak_theta_idx, peak_phi_idx] = find(PAT{1} == ref_peak, 1, 'first');
beam_phi = phi_grid(peak_phi_idx);
beam_theta = theta_grid(peak_theta_idx);
figure('Color','w','Position',[40 70 1720 430]);
for iscn = 1:numel(scenario)
    subplot(1, numel(scenario), iscn);
    PdB = pow2db_safe(PAT{iscn});
    imagesc(phi_grid, theta_grid, PdB);
    axis xy tight;
    caxis([ref_peak_dB - 80, ref_peak_dB]);
    colormap(gca, jet);
    hold on;
    plot(beam_phi, beam_theta, 'wx', 'LineWidth',1.8, 'MarkerSize',10);
    xlabel('\phi / deg');
    ylabel('\theta / deg');
    cb = colorbar;
    cb.Label.String = 'Absolute two-way angle gain / dB';
    title(sprintf(['%s\nslot %d, DFT k=%d, peak (%.0f^\\circ, %.0f^\\circ)\n' ...
        '(p,q,mh,mv)=(%d,%d,%d,%d)'], scenario(iscn).label, slot, dft_k, ...
        beam_phi, beam_theta, dft_tuple), 'Interpreter','tex');
end
sgtitle('Absolute angle gain: saved per-antenna angle-noisy DFT codebook');
save_current_figure(cfg.fig_output_dir, 'beam_pattern_impairment_comparison', cfg);
end

function plot_rd_ambiguity_impairment_comparison(cfg, scenario)
if ~cfg.save_fig, return; end

range_axis_m = cfg.ambiguity_range_axis_m(:).';
vel_axis_mps = cfg.ambiguity_velocity_axis_mps(:);
[R_grid, V_grid] = meshgrid(range_axis_m, vel_axis_mps);
delta_tau = 2 .* R_grid ./ cfg.c;
delta_fd = 2 .* V_grid ./ cfg.lambda;

P2D = cell(numel(scenario), 1);
clean_power = lfm_rd_ambiguity_power(delta_tau, delta_fd, cfg);
clean_phase = lfm_rd_ambiguity_phase(delta_tau, delta_fd, cfg);
phase_texture = rd_complex_noise_texture(size(clean_power), cfg.ambiguity_noise_texture_seed);
thermal_texture = rd_complex_noise_texture(size(clean_power), cfg.ambiguity_noise_texture_seed + 1);
for iscn = 1:numel(scenario)
    cfg_s = scenario(iscn).cfg;
    [coh, incoherent_power] = rd_noise_moments(cfg_s, true);
    z_rd = sqrt(max(coh .* clean_power, 0)) .* exp(1j .* clean_phase) + ...
        sqrt(incoherent_power ./ max(cfg.L_fast * cfg.M_pulse, 1)) .* phase_texture;
    if cfg_s.noise_power_after_filter_W > 0
        z_rd = z_rd + sqrt(10^(cfg.ambiguity_thermal_floor_dB/10)) .* thermal_texture;
    end
    P2D{iscn} = abs(z_rd).^2;
end

ref_peak = max(P2D{1}(:));
figure('Color','w','Position',[40 70 1720 430]);
tiledlayout(1, numel(scenario), 'TileSpacing','compact', 'Padding','compact');
for iscn = 1:numel(scenario)
    nexttile(iscn);
    PdB = pow2db_safe(P2D{iscn} ./ max(ref_peak, realmin));
    imagesc(range_axis_m, vel_axis_mps, PdB);
    axis xy tight;
    caxis([-80 0]);
    colormap(gca, jet);
    colorbar;
    hold on;
    contour(range_axis_m, vel_axis_mps, PdB, [-20 -10 -3], ...
        'LineColor','w', 'LineWidth',0.8, 'ShowText','off');
    plot(0, 0, 'wx', 'LineWidth',1.8, 'MarkerSize',10);
    xlabel('Range offset / m');
    ylabel('Velocity offset / m/s');
    title(scenario(iscn).label, 'Interpreter','none');
end
sgtitle(sprintf('Cumulative RD-noise cases (display thermal floor %.0f dB relative to clean peak)', ...
    cfg.ambiguity_thermal_floor_dB));
save_current_figure(cfg.fig_output_dir, 'rd_ambiguity_impairment_comparison', cfg);
end

function [coh, incoherent_power] = rd_noise_moments(cfg, self_like)
if self_like
    sigma_tx = cfg.tx_time_phase_sigma_self;
    sigma_amp_tx = cfg.tx_time_amp_sigma_self;
else
    sigma_tx = cfg.tx_time_phase_sigma_neighbor;
    sigma_amp_tx = cfg.tx_time_amp_sigma_neighbor;
end
sigma2 = sigma_tx.^2 + cfg.rx_time_phase_sigma.^2;
coh = exp(-sigma2);
second_moment = (1 + sigma_amp_tx.^2) .* (1 + cfg.rx_time_amp_sigma.^2);
incoherent_power = max(second_moment - coh, 0);
end

function texture = rd_complex_noise_texture(sz, seed)
state = rng;
cleanup = onCleanup(@() rng(state)); %#ok<NASGU>
rng(seed, 'twister');
texture = (randn(sz) + 1j .* randn(sz)) ./ sqrt(2);
texture = texture ./ sqrt(mean(abs(texture(:)).^2));
end

%% Signal model
function hw = build_hardware_impairments(cfg)
N = cfg.N_ant;
Nbs = cfg.N_BS;
state = rng;
cleanup = onCleanup(@() rng(state)); %#ok<NASGU>
rng(cfg.spatial_error_seed, 'twister');

tx_element = draw_fixed_spatial_error(N, Nbs, ...
    cfg.element_amp_sigma_dB, cfg.element_phase_sigma_deg);
tx_channel = draw_fixed_spatial_error(N, Nbs, ...
    cfg.channel_amp_sigma_dB, cfg.channel_phase_sigma_deg);
rx_element = draw_fixed_spatial_error(N, Nbs, ...
    cfg.element_amp_sigma_dB, cfg.element_phase_sigma_deg);
rx_channel = draw_fixed_spatial_error(N, Nbs, ...
    cfg.channel_amp_sigma_dB, cfg.channel_phase_sigma_deg);

hw.tx_element_eta = tx_element;
hw.tx_channel_eta = tx_channel;
hw.tx_array_eta_self = tx_element .* tx_channel;
hw.tx_array_eta_neighbor = hw.tx_array_eta_self;
hw.rx_element_eta = rx_element;
hw.rx_channel_eta = rx_channel;
hw.rx_array_eta = rx_element .* rx_channel;
end

function eta = draw_fixed_spatial_error(N, Nbs, amp_sigma_dB, phase_sigma_deg)
amp_error_dB = amp_sigma_dB .* randn(N, Nbs);
phase_error_rad = deg2rad(phase_sigma_deg) .* randn(N, Nbs);
eta = 10.^(amp_error_dB ./ 20) .* exp(1j .* phase_error_rad);
end

function hw = subset_hardware_impairments(hw_all,Nbs)
hw.tx_element_eta = hw_all.tx_element_eta(:,1:Nbs);
hw.tx_channel_eta = hw_all.tx_channel_eta(:,1:Nbs);
hw.tx_array_eta_self = hw_all.tx_array_eta_self(:,1:Nbs);
hw.tx_array_eta_neighbor = hw_all.tx_array_eta_neighbor(:,1:Nbs);
hw.rx_element_eta = hw_all.rx_element_eta(:,1:Nbs);
hw.rx_channel_eta = hw_all.rx_channel_eta(:,1:Nbs);
hw.rx_array_eta = hw_all.rx_array_eta(:,1:Nbs);
end

function noise_gain = compute_receive_noise_gain_codebook(W_codebook, hw)
Nbeam = size(W_codebook,2);
Nbs = size(hw.rx_channel_eta,2);
noise_gain = zeros(Nbeam,Nbs);
for ibs = 1:Nbs
    W_effective = hw.rx_channel_eta(:,ibs) .* W_codebook;
    noise_gain(:,ibs) = sum(abs(W_effective).^2,1).';
end
end

function wiener = build_wiener_phase_noise(cfg)
Ns = cfg.L_fast * cfg.M_pulse;
state = rng;
cleanup = onCleanup(@() rng(state)); %#ok<NASGU>
rng(cfg.wiener_phase_seed, 'twister');

tx_inc = sqrt(cfg.wiener_tx_increment_variance) .* randn(Ns, cfg.N_BS);
rx_inc = sqrt(cfg.wiener_rx_increment_variance) .* randn(Ns, cfg.N_BS);
tx_phase = cumsum(tx_inc,1);
rx_phase = cumsum(rx_inc,1);

wiener.mu = complex(zeros(cfg.N_BS,cfg.N_BS));
wiener.kernel_residual = cell(cfg.N_BS,cfg.N_BS);
wiener.range_kernel_residual = cell(cfg.N_BS,cfg.N_BS);
wiener.fast_center = floor(cfg.L_fast/2) + 1;
wiener.doppler_center = floor(cfg.M_pulse/2) + 1;
for itx = 1:cfg.N_BS
    for irx = 1:cfg.N_BS
        phasor = exp(1j .* (tx_phase(:,itx) - rx_phase(:,irx)));
        phase_grid = reshape(phasor,cfg.L_fast,cfg.M_pulse);
        kernel = fftshift(fft2(phase_grid) ./ Ns).';
        wiener.mu(itx,irx) = mean(phasor);
        kernel(wiener.doppler_center,wiener.fast_center) = 0;
        wiener.kernel_residual{itx,irx} = kernel;
        % The zero-Doppler row is the coherently accumulated fast-time
        % Wiener spectrum. Using it for every path removes Doppler
        % discrimination while retaining the range leakage realization.
        wiener.range_kernel_residual{itx,irx} = ...
            kernel(wiener.doppler_center,:);
    end
end
end

function wiener = subset_wiener_phase_noise(wiener_all,Nbs)
wiener.mu = wiener_all.mu(1:Nbs,1:Nbs);
wiener.kernel_residual = wiener_all.kernel_residual(1:Nbs,1:Nbs);
wiener.range_kernel_residual = ...
    wiener_all.range_kernel_residual(1:Nbs,1:Nbs);
wiener.fast_center = wiener_all.fast_center;
wiener.doppler_center = wiener_all.doppler_center;
end

function leakage = lookup_wiener_range_leakage( ...
        paths, receiver, delta_tau, cfg, wiener)
% Range-only dimension ablation: every path is evaluated without a
% relative-Doppler-bin offset. Only its delay offset selects a Wiener
% leakage sample.
dr = round(-delta_tau .* cfg.B);
leakage = complex(zeros(size(delta_tau)));
for itx = 1:cfg.N_BS
    rows = find(paths.station == itx);
    if isempty(rows)
        continue;
    end
    ir = wiener.fast_center + dr(rows,:);
    valid = ir >= 1 & ir <= cfg.L_fast;
    vals = complex(zeros(size(ir)));
    kernel = wiener.range_kernel_residual{itx,receiver};
    vals(valid) = kernel(ir(valid));
    leakage(rows,:) = vals;
end
end

function leakage = lookup_wiener_leakage( ...
        paths, receiver, delta_tau, delta_fd, cfg, wiener)
dr = round(-delta_tau .* cfg.B);
dv = round(-delta_fd .* cfg.M_pulse .* cfg.PRI);
leakage = complex(zeros(size(delta_tau)));
for itx = 1:cfg.N_BS
    rows = find(paths.station == itx);
    if isempty(rows)
        continue;
    end
    ir = wiener.fast_center + dr(rows,:);
    iv = wiener.doppler_center + dv(rows,:);
    valid = ir >= 1 & ir <= cfg.L_fast & ...
        iv >= 1 & iv <= cfg.M_pulse;
    vals = complex(zeros(size(ir)));
    kernel = wiener.kernel_residual{itx,receiver};
    vals(valid) = kernel(sub2ind(size(kernel),iv(valid),ir(valid)));
    leakage(rows,:) = vals;
end
end

function paths = build_all_paths(BS, Obs, pT, vT, cfg)
Ntar = size(pT,2);
Nbs = size(BS,2);
pO = BS(:,Obs);
neighbor_idx = setdiff(1:Nbs, Obs);
N_path = Ntar + numel(neighbor_idx) + numel(neighbor_idx)*Ntar;
Ptx = cfg.Ptx_W * 10^(cfg.tx_power_gain_dB/10);

paths.type = zeros(N_path,1);
paths.station = zeros(N_path,1);
paths.receiver = Obs * ones(N_path,1);
paths.target = zeros(N_path,1);
paths.tau = zeros(N_path,1);
paths.fd = zeros(N_path,1);
paths.P0 = zeros(N_path,1);
paths.phase0 = zeros(N_path,1);
paths.phi_tx = zeros(N_path,1);
paths.theta_tx = zeros(N_path,1);
paths.phi_rx = zeros(N_path,1);
paths.theta_rx = zeros(N_path,1);

qidx = 0;
for k = 1:Ntar
    qidx = qidx + 1;
    R = norm(pT(:,k) - pO);
    u_ro = unit_vec(pT(:,k) - pO);
    [phi, theta] = local_phi_theta_range(pT(:,k), pO, cfg.sec_bias_rad);
    paths.type(qidx) = 1;
    paths.station(qidx) = Obs;
    paths.target(qidx) = k;
    paths.tau(qidx) = 2*R / cfg.c;
    paths.fd(qidx) = 2 * dot(vT(:,k), u_ro) / cfg.lambda;
    paths.P0(qidx) = cfg.self_path_extra_loss * Ptx * cfg.RCS * cfg.lambda^2 / ((4*pi)^3 * max(R,1)^4);
    paths.phase0(qidx) = path_initial_phase(paths.tau(qidx), cfg);
    paths.phi_tx(qidx) = phi;
    paths.theta_tx(qidx) = theta;
    paths.phi_rx(qidx) = phi;
    paths.theta_rx(qidx) = theta;
end

for ib = 1:numel(neighbor_idx)
    b = neighbor_idx(ib);
    qidx = qidx + 1;
    R = norm(BS(:,b) - pO);
    [phi_tx, theta_tx] = local_phi_theta_range(pO, BS(:,b), cfg.sec_bias_rad);
    [phi_rx, theta_rx] = local_phi_theta_range(BS(:,b), pO, cfg.sec_bias_rad);
    paths.type(qidx) = 2;
    paths.station(qidx) = b;
    paths.target(qidx) = 0;
    paths.tau(qidx) = R / cfg.c;
    paths.fd(qidx) = 0;
    paths.P0(qidx) = cfg.direct_path_extra_loss * Ptx * cfg.lambda^2 / ((4*pi)^2 * max(R,1)^2);
    paths.phase0(qidx) = path_initial_phase(paths.tau(qidx), cfg);
    paths.phi_tx(qidx) = phi_tx;
    paths.theta_tx(qidx) = theta_tx;
    paths.phi_rx(qidx) = phi_rx;
    paths.theta_rx(qidx) = theta_rx;
end

for ib = 1:numel(neighbor_idx)
    b = neighbor_idx(ib);
    pB = BS(:,b);
    for k = 1:Ntar
        qidx = qidx + 1;
        Rtx = norm(pT(:,k) - pB);
        Rrx = norm(pT(:,k) - pO);
        u_tx = unit_vec(pT(:,k) - pB);
        u_rx = unit_vec(pT(:,k) - pO);
        [phi_tx, theta_tx] = local_phi_theta_range(pT(:,k), pB, cfg.sec_bias_rad);
        [phi_rx, theta_rx] = local_phi_theta_range(pT(:,k), pO, cfg.sec_bias_rad);
        paths.type(qidx) = 3;
        paths.station(qidx) = b;
        paths.target(qidx) = k;
        paths.tau(qidx) = (Rtx + Rrx) / cfg.c;
        paths.fd(qidx) = dot(vT(:,k), u_tx + u_rx) / cfg.lambda;
        paths.P0(qidx) = cfg.bistatic_path_extra_loss * Ptx * cfg.RCS * cfg.lambda^2 / ...
            ((4*pi)^3 * max(Rtx,1)^2 * max(Rrx,1)^2);
        paths.phase0(qidx) = path_initial_phase(paths.tau(qidx), cfg);
        paths.phi_tx(qidx) = phi_tx;
        paths.theta_tx(qidx) = theta_tx;
        paths.phi_rx(qidx) = phi_rx;
        paths.theta_rx(qidx) = theta_rx;
    end
end
end

function ph = path_initial_phase(tau, cfg)
switch lower(cfg.path_phase_mode)
    case 'random'
        ph = 2*pi*rand(size(tau));
    case 'propagation'
        ph = mod(-2*pi*cfg.fc.*tau, 2*pi);
    case 'zero'
        ph = zeros(size(tau));
    otherwise
        error('Unknown cfg.path_phase_mode = %s', cfg.path_phase_mode);
end
end

function gain_cache = compute_path_codebook_gain_cache(paths, W_codebook, hw, cfg)
% Precompute each path's Tx and Rx field response to every retained beam.
% MC realizations then change only the per-station column order.
N_path = numel(paths.type);
N_beam = size(W_codebook,2);
gain_cache.Gtx = complex(zeros(N_path, N_beam));
gain_cache.Grx = complex(zeros(N_path, N_beam));
obs = paths.receiver(1);
rx_eta = hw.rx_array_eta(:,obs);
chunk = 2048;
for i0 = 1:chunk:N_path
    idx = i0:min(i0 + chunk - 1, N_path);
    A_tx = steering_mat(paths.phi_tx(idx), paths.theta_tx(idx), cfg);
    A_rx = steering_mat(paths.phi_rx(idx), paths.theta_rx(idx), cfg);
    st = paths.station(idx);
    E_tx = complex(zeros(size(A_tx)));
    is_self = (st == obs);
    if any(is_self)
        E_tx(:,is_self) = hw.tx_array_eta_self(:,st(is_self));
    end
    if any(~is_self)
        E_tx(:,~is_self) = hw.tx_array_eta_neighbor(:,st(~is_self));
    end
    Gtx = (conj(A_tx) .* E_tx).' * W_codebook;
    Grx = (W_codebook' * (rx_eta .* A_rx)).';
    gain_cache.Gtx(idx,:) = ...
        element_field_gain(paths.phi_tx(idx), paths.theta_tx(idx), cfg) .* Gtx;
    gain_cache.Grx(idx,:) = ...
        element_field_gain(paths.phi_rx(idx), paths.theta_rx(idx), cfg) .* Grx;
end
end

function [angle_cache, rx_noise_gain_slot] = apply_independent_slot_orders( ...
        paths, gain_cache, slot_order, obs, rx_noise_gain_codebook)
% A path uses the slot order of its transmitting station. Reception uses
% the observing station's own slot order. Its actual noisy-beam norm also
% sets the thermal-noise gain in each receiving slot.
N_path = numel(paths.type);
T_slot = size(slot_order,1);
Nbs = size(slot_order,2);
Gtx_slot = complex(zeros(N_path, T_slot));
for ibs = 1:Nbs
    idx = (paths.station == ibs);
    if any(idx)
        beam_idx = double(slot_order(:,ibs)).';
        Gtx_slot(idx,:) = gain_cache.Gtx(idx,beam_idx);
    end
end
rx_beam_idx = double(slot_order(:,obs)).';
Grx_slot = gain_cache.Grx(:,rx_beam_idx);
angle_cache = Gtx_slot .* Grx_slot;
rx_noise_gain_slot = rx_noise_gain_codebook(rx_beam_idx,obs);
rx_noise_gain_slot = rx_noise_gain_slot(:).';
end

function angle_cache = compute_path_angle_cache(paths, W_slot, hw, cfg)
% G_T and G_R use the same absolute array-plus-element gain model, evaluated
% at the departure and arrival angles respectively. No pattern normalization
% is performed in the signal calculation.
N_path = numel(paths.type);
T_slot = size(W_slot, 2);
angle_cache = complex(zeros(N_path, T_slot));
obs = paths.receiver(1);
rx_eta = hw.rx_array_eta(:, obs);
chunk = 2048;
for i0 = 1:chunk:N_path
    idx = i0:min(i0 + chunk - 1, N_path);
    A_tx = steering_mat(paths.phi_tx(idx), paths.theta_tx(idx), cfg);
    A_rx = steering_mat(paths.phi_rx(idx), paths.theta_rx(idx), cfg);
    st = paths.station(idx);
    E_tx = complex(zeros(size(A_tx)));
    is_self = (st == obs);
    if any(is_self)
        E_tx(:, is_self) = hw.tx_array_eta_self(:, st(is_self));
    end
    if any(~is_self)
        E_tx(:, ~is_self) = hw.tx_array_eta_neighbor(:, st(~is_self));
    end
    Gtx = (conj(A_tx) .* E_tx).' * W_slot;
    Grx = (W_slot' * (rx_eta .* A_rx)).';
    Gtx = element_field_gain(paths.phi_tx(idx), paths.theta_tx(idx), cfg) .* Gtx;
    Grx = element_field_gain(paths.phi_rx(idx), paths.theta_rx(idx), cfg) .* Grx;
    angle_cache(idx, :) = Gtx .* Grx;
end
end

function gain_field = element_field_gain(phi_deg, theta_deg, cfg)
persistent gain_dB az_deg el_deg cached_file
if isempty(cached_file) || ~strcmp(cached_file, cfg.element_pattern_file)
    if exist(cfg.element_pattern_file, 'file') ~= 2
        error('Element pattern not found: %s', cfg.element_pattern_file);
    end
    S = load(cfg.element_pattern_file, 'element_gain_dB', 'az_deg', 'el_deg');
    gain_dB = double(S.element_gain_dB);
    az_deg = double(S.az_deg(:).');
    el_deg = double(S.el_deg(:));
    if ~isequal(size(gain_dB), [numel(el_deg), numel(az_deg)])
        error('Element pattern dimensions do not match its angle axes.');
    end
    gain_dB = [gain_dB, gain_dB(:,1)];
    az_deg = [az_deg, 360];
    cached_file = cfg.element_pattern_file;
end
phi_query = mod(double(phi_deg), 360);
theta_query = min(max(double(theta_deg), el_deg(1)), el_deg(end));
g_dB = interp2(az_deg, el_deg, gain_dB, phi_query, theta_query, 'linear');
gain_field = 10.^(g_dB(:) / 20);
end

function rd_cache = precompute_rd_cache(paths, active_idx, cfg, wiener)
N_path = numel(paths.type);
Na = numel(active_idx);
rd_cache = complex(zeros(N_path, Na));
if Na == 0
    return;
end

sig_idx = zeros(Na, 1);
for ia = 1:Na
    sig_idx(ia) = find(paths.type == 1 & paths.target == active_idx(ia), 1, 'first');
end
tau_q = paths.tau(sig_idx);

obs = paths.receiver(1);
mu_path = wiener.mu(sub2ind(size(wiener.mu), ...
    paths.station, obs .* ones(size(paths.station))));

blk = max(1, floor(4e6 / max(N_path, 1)));
tau_p = paths.tau(:);
for i0 = 1:blk:Na
    cols = i0:min(i0 + blk - 1, Na);
    delta_tau = tau_p - tau_q(cols).';
    clean_power = lfm_range_ambiguity_power(delta_tau, cfg);
    clean_phase = lfm_range_ambiguity_phase(delta_tau, cfg);
    leakage = lookup_wiener_range_leakage( ...
        paths, obs, delta_tau, cfg, wiener);
    rd_cache(:,cols) = mu_path .* sqrt(max(clean_power,0)) .* ...
        exp(1j .* clean_phase) + leakage;
end
end

function [best_sinr, best_parts, best_slot] = compute_best_slot_sinr( ...
        paths, rd_cache, angle_cache, active_idx, cfg, rx_noise_gain_slot)
Nactive = numel(active_idx);
best_sinr = -inf(Nactive, 1);
best_parts = zeros(Nactive, 6);
best_slot = zeros(Nactive, 1);

self_path_idx = find(paths.type == 1);
sig_path_for_active = zeros(Nactive, 1);
for ia = 1:Nactive
    sig_path_for_active(ia) = find(paths.type == 1 & paths.target == active_idx(ia), 1, 'first');
end
sig_rd_linear_idx = sub2ind(size(rd_cache), sig_path_for_active, (1:Nactive).');
dir_mask = (paths.type == 2);
bi_mask = (paths.type == 3);
sqrtP_phase = sqrt(paths.P0(:)) .* exp(1j*paths.phase0(:));

T_slot = size(angle_cache, 2);
if numel(rx_noise_gain_slot) ~= T_slot
    error('Receive-noise gain must contain one value per slot.');
end
dir_idx = find(dir_mask);
bi_idx = find(bi_mask);

% Group the per-path complex amplitudes once, then evaluate every slot with
% a single matrix product per group. The cached response contains range
% matching only; azimuth/elevation Tx/Rx gains remain in angle_cache.
B_self = sqrtP_phase(self_path_idx) .* angle_cache(self_path_idx, :);
B_dir = sqrtP_phase(dir_idx) .* angle_cache(dir_idx, :);
B_bi = sqrtP_phase(bi_idx) .* angle_cache(bi_idx, :);

Z_self_total = rd_cache(self_path_idx, :).' * B_self;
Z_dir = rd_cache(dir_idx, :).' * B_dir;
Z_bi = rd_cache(bi_idx, :).' * B_bi;

Z_sig = (sqrtP_phase(sig_path_for_active) .* rd_cache(sig_rd_linear_idx)) ...
    .* angle_cache(sig_path_for_active, :);
Z_self = Z_self_total - Z_sig;
Z_int = Z_self + Z_dir + Z_bi;

Psig = abs(Z_sig).^2;
I_total = abs(Z_int).^2;
Pn_slot = cfg.noise_power_after_filter_W .* rx_noise_gain_slot(:).';
SINR = Psig ./ max(I_total + Pn_slot, realmin);

[best_sinr, best_slot] = max(SINR, [], 2);
lin = sub2ind([Nactive, T_slot], (1:Nactive).', best_slot);
best_noise = Pn_slot(best_slot(:));
best_noise = best_noise(:);
best_parts = [Psig(lin), I_total(lin), abs(Z_self(lin)).^2, ...
    abs(Z_dir(lin)).^2, abs(Z_bi(lin)).^2, best_noise];
end

function p = lfm_range_ambiguity_power(delta_tau, cfg)
% LFM fast-time matched-filter response with Doppler discrimination removed.
% This is the delta_fd=0 slice without the slow-time Dirichlet factor.
T = cfg.T_chirp;
K = cfg.K;
overlap = max(T - abs(delta_tau), 0);
range_arg = K .* delta_tau .* overlap;
range_amp = (overlap ./ T) .* abs(sinc_local(range_arg));
p = range_amp .^ 2;
p(overlap <= 0) = 0;
end

function ph = lfm_range_ambiguity_phase(delta_tau, cfg)
T = cfg.T_chirp;
K = cfg.K;
overlap = max(T - abs(delta_tau), 0);
ph = pi .* K .* delta_tau .* overlap;
ph(overlap <= 0) = 0;
end

function rd_complex = compute_path_rd_complex_to_target(paths, q_target, cfg)
sig_path = find(paths.type == 1 & paths.target == q_target, 1, 'first');
if isempty(sig_path)
    error('Cannot find self signal path for target %d.', q_target);
end
tau_q = paths.tau(sig_path);
fd_q = paths.fd(sig_path);
delta_tau = paths.tau(:) - tau_q;
delta_fd = paths.fd(:) - fd_q;
clean_power = lfm_rd_ambiguity_power(delta_tau, delta_fd, cfg);
clean_phase = lfm_rd_ambiguity_phase(delta_tau, delta_fd, cfg);

obs = paths.receiver(1);
self_like = paths.station == obs;
sigma_tx = zeros(size(paths.type));
sigma_amp_tx = zeros(size(paths.type));
sigma_tx(self_like) = cfg.tx_time_phase_sigma_self;
sigma_tx(~self_like) = cfg.tx_time_phase_sigma_neighbor;
sigma_amp_tx(self_like) = cfg.tx_time_amp_sigma_self;
sigma_amp_tx(~self_like) = cfg.tx_time_amp_sigma_neighbor;
sigma2 = sigma_tx.^2 + cfg.rx_time_phase_sigma.^2;
coh = exp(-sigma2);
second_moment = (1 + sigma_amp_tx.^2) .* (1 + cfg.rx_time_amp_sigma.^2);
incoherent_power = max(second_moment - coh, 0);
leakage_power = incoherent_power ./ max(cfg.L_fast * cfg.M_pulse, 1);
rd_power = coh .* clean_power + leakage_power;
rd_complex = sqrt(max(rd_power, 0)) .* exp(1j*clean_phase);
end

function p = lfm_rd_ambiguity_power(delta_tau, delta_fd, cfg)
T = cfg.T_chirp;
K = cfg.K;
overlap = max(T - abs(delta_tau), 0);
range_arg = (delta_fd + K .* delta_tau) .* overlap;
range_amp = (overlap ./ T) .* abs(sinc_local(range_arg));
dop_arg = delta_fd .* cfg.PRI;
dop_amp = abs(dirichlet_norm(dop_arg, cfg.M_pulse));
p = (range_amp .* dop_amp).^2;
p(overlap <= 0) = 0;
end

function ph = lfm_rd_ambiguity_phase(delta_tau, delta_fd, cfg)
T = cfg.T_chirp;
K = cfg.K;
overlap = max(T - abs(delta_tau), 0);
ph = pi .* (delta_fd + K .* delta_tau) .* overlap + ...
    pi .* (cfg.M_pulse - 1) .* delta_fd .* cfg.PRI;
ph(overlap <= 0) = 0;
end

function y = sinc_local(x)
y = ones(size(x));
idx = abs(x) > 1e-12;
y(idx) = sin(pi*x(idx)) ./ (pi*x(idx));
end

function y = dirichlet_norm(x, M)
den = sin(pi*x);
num = sin(pi*M*x);
y = ones(size(x));
idx = abs(den) > 1e-12;
y(idx) = abs(num(idx) ./ (M .* den(idx)));
end

%% Output
function [best_mc, worst_mc] = select_best_worst_mc(SINR5)
[Nbs_case, Ntar_case, ~] = size(SINR5);
best_mc = zeros(Nbs_case, Ntar_case);
worst_mc = zeros(Nbs_case, Ntar_case);
for ib = 1:Nbs_case
    for it = 1:Ntar_case
        v = reshape(SINR5(ib,it,:), [], 1);
        valid = find(isfinite(v));
        if isempty(valid), continue; end
        [~,j_best] = max(v(valid));
        [~,j_worst] = min(v(valid));
        best_mc(ib,it) = valid(j_best);
        worst_mc(ib,it) = valid(j_worst);
    end
end
end

function [MC_TABLE, RANGE_TABLE] = build_mc_summary_tables( ...
    cfg, N_selected, SINR5, SINR50, IoT50, IoT95, best_mc, worst_mc)
Nbs_case = numel(cfg.N_BS_set);
Ntar_case = numel(cfg.Ntarget_set);
N_MC = cfg.N_MC;
Nrow = Nbs_case * Ntar_case * N_MC;

NoiseScenario_col = repmat(string(cfg.mc_noise_profile), Nrow, 1);
N_BS_col = zeros(Nrow,1);
N_target_col = zeros(Nrow,1);
N_selected_col = zeros(Nrow,1);
MC_col = zeros(Nrow,1);
SINR5_col = nan(Nrow,1);
SINR50_col = nan(Nrow,1);
IoT50_col = nan(Nrow,1);
IoT95_col = nan(Nrow,1);
IsBest_col = false(Nrow,1);
IsWorst_col = false(Nrow,1);

irow = 0;
for ib = 1:Nbs_case
    for it = 1:Ntar_case
        for imc = 1:N_MC
            irow = irow + 1;
            N_BS_col(irow) = cfg.N_BS_set(ib);
            N_target_col(irow) = cfg.Ntarget_set(it);
            N_selected_col(irow) = N_selected(ib,it);
            MC_col(irow) = imc;
            SINR5_col(irow) = SINR5(ib,it,imc);
            SINR50_col(irow) = SINR50(ib,it,imc);
            IoT50_col(irow) = IoT50(ib,it,imc);
            IoT95_col(irow) = IoT95(ib,it,imc);
            IsBest_col(irow) = (imc == best_mc(ib,it));
            IsWorst_col(irow) = (imc == worst_mc(ib,it));
        end
    end
end
MC_TABLE = table(NoiseScenario_col, N_BS_col, N_target_col, N_selected_col, MC_col, ...
    SINR5_col, SINR50_col, IoT50_col, IoT95_col, IsBest_col, IsWorst_col, ...
    'VariableNames', {'NoiseScenario','N_BS','N_target','N_selected','MC', ...
    'SINR5_dB','SINR50_dB','IoT50_dB','IoT95_dB', ...
    'IsBestSINR5','IsWorstSINR5'});

Ncase = Nbs_case * Ntar_case;
R_NoiseScenario = repmat(string(cfg.mc_noise_profile), Ncase, 1);
R_N_BS = zeros(Ncase,1);
R_N_target = zeros(Ncase,1);
R_N_selected = zeros(Ncase,1);
R_BestMC = zeros(Ncase,1);
R_WorstMC = zeros(Ncase,1);
R_BestSINR5 = nan(Ncase,1);
R_WorstSINR5 = nan(Ncase,1);
R_SINR5Range = nan(Ncase,1);
R_SINR5Std = nan(Ncase,1);
R_IoTAtBest = nan(Ncase,1);
R_IoTAtWorst = nan(Ncase,1);
R_IoTDifference = nan(Ncase,1);
R_MinIoT95 = nan(Ncase,1);
R_MaxIoT95 = nan(Ncase,1);
R_IoT95Range = nan(Ncase,1);
R_IoT95Std = nan(Ncase,1);
R_SINR5IoT95Correlation = nan(Ncase,1);
R_MinIoTMC = zeros(Ncase,1);
R_MaxIoTMC = zeros(Ncase,1);

icase = 0;
for ib = 1:Nbs_case
    for it = 1:Ntar_case
        icase = icase + 1;
        s = reshape(SINR5(ib,it,:), [], 1);
        q = reshape(IoT95(ib,it,:), [], 1);
        bm = best_mc(ib,it);
        wm = worst_mc(ib,it);
        R_N_BS(icase) = cfg.N_BS_set(ib);
        R_N_target(icase) = cfg.Ntarget_set(it);
        R_N_selected(icase) = N_selected(ib,it);
        R_BestMC(icase) = bm;
        R_WorstMC(icase) = wm;
        if bm > 0
            R_BestSINR5(icase) = s(bm);
            R_WorstSINR5(icase) = s(wm);
            R_SINR5Range(icase) = s(bm) - s(wm);
            R_SINR5Std(icase) = std(s(isfinite(s)), 0);
            R_IoTAtBest(icase) = q(bm);
            R_IoTAtWorst(icase) = q(wm);
            R_IoTDifference(icase) = q(wm) - q(bm);
        end
        valid_q = find(isfinite(q));
        if ~isempty(valid_q)
            [R_MinIoT95(icase),jq_min] = min(q(valid_q));
            [R_MaxIoT95(icase),jq_max] = max(q(valid_q));
            R_MinIoTMC(icase) = valid_q(jq_min);
            R_MaxIoTMC(icase) = valid_q(jq_max);
            R_IoT95Range(icase) = R_MaxIoT95(icase) - R_MinIoT95(icase);
            R_IoT95Std(icase) = std(q(valid_q), 0);
        end
        valid_pair = isfinite(s) & isfinite(q);
        if nnz(valid_pair) >= 2
            C = corrcoef(s(valid_pair),q(valid_pair));
            R_SINR5IoT95Correlation(icase) = C(1,2);
        end
    end
end
RANGE_TABLE = table(R_NoiseScenario, R_N_BS, R_N_target, R_N_selected, R_BestMC, R_WorstMC, ...
    R_BestSINR5, R_WorstSINR5, R_SINR5Range, R_SINR5Std, ...
    R_IoTAtBest, R_IoTAtWorst, R_IoTDifference, ...
    R_MinIoT95, R_MaxIoT95, R_IoT95Range, R_IoT95Std, ...
    R_SINR5IoT95Correlation, ...
    R_MinIoTMC, R_MaxIoTMC, ...
    'VariableNames', {'NoiseScenario','N_BS','N_target','N_selected','BestMC_by_SINR5', ...
    'WorstMC_by_SINR5','BestSINR5_dB','WorstSINR5_dB','SINR5Range_dB', ...
    'SINR5Std_dB','IoT95AtBestSINR_MC_dB','IoT95AtWorstSINR_MC_dB', ...
    'IoT95Difference_dB','MinIoT95_dB','MaxIoT95_dB','IoT95Range_dB', ...
    'IoT95Std_dB','SINR5_IoT95_Correlation','MinIoT95_MC','MaxIoT95_MC'});
end

function [T, SINR5_mean, SINR5_std, IoT95_mean, IoT95_std] = ...
        build_mc_average_summary(cfg, N_selected, SINR5, IoT95)
SINR5_mean = mean(SINR5,3,'omitnan');
SINR5_std = std(SINR5,0,3,'omitnan');
IoT95_mean = mean(IoT95,3,'omitnan');
IoT95_std = std(IoT95,0,3,'omitnan');

Ncase = numel(cfg.N_BS_set) * numel(cfg.Ntarget_set);
N_BS = zeros(Ncase,1);
N_target = zeros(Ncase,1);
N_selected_col = zeros(Ncase,1);
N_MC = cfg.N_MC .* ones(Ncase,1);
MeanSINR5_dB = nan(Ncase,1);
StdSINR5_dB = nan(Ncase,1);
MinSINR5_dB = nan(Ncase,1);
MaxSINR5_dB = nan(Ncase,1);
MeanIoT95_dB = nan(Ncase,1);
StdIoT95_dB = nan(Ncase,1);
MinIoT95_dB = nan(Ncase,1);
MaxIoT95_dB = nan(Ncase,1);

irow = 0;
for ib = 1:numel(cfg.N_BS_set)
    for it = 1:numel(cfg.Ntarget_set)
        irow = irow + 1;
        s = reshape(SINR5(ib,it,:),[],1);
        q = reshape(IoT95(ib,it,:),[],1);
        N_BS(irow) = cfg.N_BS_set(ib);
        N_target(irow) = cfg.Ntarget_set(it);
        N_selected_col(irow) = N_selected(ib,it);
        MeanSINR5_dB(irow) = SINR5_mean(ib,it);
        StdSINR5_dB(irow) = SINR5_std(ib,it);
        MinSINR5_dB(irow) = min(s,[],'omitnan');
        MaxSINR5_dB(irow) = max(s,[],'omitnan');
        MeanIoT95_dB(irow) = IoT95_mean(ib,it);
        StdIoT95_dB(irow) = IoT95_std(ib,it);
        MinIoT95_dB(irow) = min(q,[],'omitnan');
        MaxIoT95_dB(irow) = max(q,[],'omitnan');
    end
end
T = table(N_BS,N_target,N_selected_col,N_MC, ...
    MeanSINR5_dB,StdSINR5_dB,MinSINR5_dB,MaxSINR5_dB, ...
    MeanIoT95_dB,StdIoT95_dB,MinIoT95_dB,MaxIoT95_dB, ...
    'VariableNames',{'N_BS','N_target','N_selected','N_MC', ...
    'MeanSINR5_dB','StdSINR5_dB','MinSINR5_dB','MaxSINR5_dB', ...
    'MeanIoT95_dB','StdIoT95_dB','MinIoT95_dB','MaxIoT95_dB'});
end

function plot_mc_average_bar(mean_metric, std_metric, cfg, y_label, main_title, file_name)
if ~cfg.save_fig, return; end
fig = figure('Color','w','Position',[100 80 1180 760]);
ax = axes(fig); hold(ax,'on'); grid(ax,'on'); box(ax,'on');
b = bar(ax,1:numel(cfg.N_BS_set),mean_metric,'grouped');
colors = lines(numel(cfg.Ntarget_set));
legend_labels = cell(1,numel(cfg.Ntarget_set));
all_x = zeros(size(mean_metric));
for it = 1:numel(cfg.Ntarget_set)
    b(it).FaceColor = colors(it,:);
    all_x(:,it) = b(it).XEndPoints(:);
    legend_labels{it} = sprintf('N_T=%d',cfg.Ntarget_set(it));
end
for it = 1:numel(cfg.Ntarget_set)
    errorbar(ax,all_x(:,it),mean_metric(:,it),std_metric(:,it), ...
        'k','LineStyle','none','LineWidth',1.1,'CapSize',7, ...
        'HandleVisibility','off');
end

lower = mean_metric-std_metric;
upper = mean_metric+std_metric;
data_span = max(upper(:))-min(lower(:));
padding = max(0.6,0.12*max(data_span,1));
y_low = min(lower(:))-padding;
if all(lower(:) >= 0)
    y_low = 0;
end
y_high = max(upper(:))+1.7*padding;
ylim(ax,[y_low,y_high]);
for it = 1:numel(cfg.Ntarget_set)
    for ib = 1:numel(cfg.N_BS_set)
        text(ax,all_x(ib,it),upper(ib,it)+0.15*padding, ...
            sprintf('%.2f',mean_metric(ib,it)), ...
            'HorizontalAlignment','center','VerticalAlignment','bottom', ...
            'FontSize',9,'Color',[0.15 0.15 0.15]);
    end
end
if contains(y_label,'IoT')
    h0 = yline(ax,0,'--','I=N_{th}','Color',[0.35 0.35 0.35], ...
        'LineWidth',1.1,'LabelHorizontalAlignment','left');
    h0.HandleVisibility = 'off';
end
xticks(ax,1:numel(cfg.N_BS_set));
xticklabels(ax,string(cfg.N_BS_set));
xlabel(ax,'Number of base stations, N_{BS}');
ylabel(ax,y_label);
title(ax,{main_title, ...
    sprintf('Bars: mean across %d slot-order MC runs; error bars: +/-1 standard deviation', ...
    cfg.N_MC)});
legend(ax,b,legend_labels,'Location','bestoutside');
save_current_figure(cfg.fig_output_dir,file_name,cfg);
end

function plot_mc_metric_grid(metric, best_mc, worst_mc, cfg, y_label, main_title, file_name)
if ~cfg.save_fig, return; end
figure('Color','w','Position',[35 35 1550 930]);
tl = tiledlayout(numel(cfg.N_BS_set), numel(cfg.Ntarget_set), ...
    'TileSpacing','compact', 'Padding','compact');
legend_handles = gobjects(4,1);
for ib = 1:numel(cfg.N_BS_set)
    for it = 1:numel(cfg.Ntarget_set)
        nexttile; hold on; grid on;
        v = reshape(metric(ib,it,:), [], 1);
        h1 = plot(1:cfg.N_MC, v, '-o', 'Color',[0.00 0.45 0.74], ...
            'MarkerFaceColor',[0.00 0.45 0.74], 'LineWidth',1.4, 'MarkerSize',4);
        bm = best_mc(ib,it);
        wm = worst_mc(ib,it);
        h2 = plot(bm, v(bm), 'p', 'Color',[0.10 0.55 0.20], ...
            'MarkerFaceColor',[0.10 0.55 0.20], 'MarkerSize',10);
        h3 = plot(wm, v(wm), 's', 'Color',[0.80 0.15 0.15], ...
            'MarkerFaceColor',[0.80 0.15 0.15], 'MarkerSize',7);
        v_mean = mean(v,'omitnan');
        h4 = yline(v_mean,'--','Color',[0.35 0.35 0.35],'LineWidth',1.1);
        if ib == 1 && it == 1
            legend_handles = [h1; h2; h3; h4];
        end
        xlim([0.5 cfg.N_MC + 0.5]);
        tick_step = max(1,ceil(cfg.N_MC/10));
        xticks(unique([1:tick_step:cfg.N_MC,cfg.N_MC]));
        title(sprintf('N_{BS}=%d, N_T=%d, mean=%.2f, range=%.2f dB', ...
            cfg.N_BS_set(ib), cfg.Ntarget_set(it), v_mean, max(v)-min(v)));
        if ib == numel(cfg.N_BS_set), xlabel('MC index'); end
        if it == 1, ylabel(y_label); end
    end
end
lgd = legend(legend_handles, ...
    {'All MC','Best SINR5 MC','Worst SINR5 MC', ...
    sprintf('%d-MC mean',cfg.N_MC)}, ...
    'Orientation','horizontal');
lgd.Layout.Tile = 'south';
title(tl, main_title);
save_current_figure(cfg.fig_output_dir, file_name, cfg);
end

function plot_best_worst_mc_cdf(DATA, best_mc, worst_mc, cfg, ...
    x_label, percentile_y, main_title, file_name)
if ~cfg.save_fig, return; end
figure('Color','w','Position',[35 35 1550 930]);
tl = tiledlayout(numel(cfg.N_BS_set), numel(cfg.Ntarget_set), ...
    'TileSpacing','compact', 'Padding','compact');
legend_handles = gobjects(2,1);
for ib = 1:numel(cfg.N_BS_set)
    for it = 1:numel(cfg.Ntarget_set)
        nexttile; hold on; grid on;
        bm = best_mc(ib,it);
        wm = worst_mc(ib,it);
        x_best = sort(DATA{ib,it,bm}(:));
        x_worst = sort(DATA{ib,it,wm}(:));
        y_best = (1:numel(x_best)).' ./ max(numel(x_best),1);
        y_worst = (1:numel(x_worst)).' ./ max(numel(x_worst),1);
        h1 = plot(x_best, y_best, '-', 'Color',[0.10 0.55 0.20], 'LineWidth',1.9);
        h2 = plot(x_worst, y_worst, '--', 'Color',[0.80 0.15 0.15], 'LineWidth',1.9);
        hp = yline(percentile_y, ':', 'Color',[0.35 0.35 0.35]);
        hp.HandleVisibility = 'off';
        if contains(x_label,'IoT')
            h0 = xline(0,'--','Color',[0.45 0.45 0.45]);
            h0.HandleVisibility = 'off';
        end
        if ib == 1 && it == 1
            legend_handles = [h1; h2];
        end
        ylim([0 1]);
        title(sprintf('N_{BS}=%d, N_T=%d; MC %d vs %d', ...
            cfg.N_BS_set(ib), cfg.Ntarget_set(it), bm, wm));
        if ib == numel(cfg.N_BS_set), xlabel(x_label); end
        if it == 1, ylabel('CDF'); end
    end
end
lgd = legend(legend_handles, {'Best SINR5 schedule','Worst SINR5 schedule'}, ...
    'Orientation','horizontal');
lgd.Layout.Tile = 'south';
title(tl, main_title);
save_current_figure(cfg.fig_output_dir, file_name, cfg);
end

function plot_mc_sinr_iot_relationship(SINR5, IoT95, best_mc, worst_mc, cfg)
if ~cfg.save_fig, return; end
figure('Color','w','Position',[35 35 1550 930]);
tl = tiledlayout(numel(cfg.N_BS_set), numel(cfg.Ntarget_set), ...
    'TileSpacing','compact', 'Padding','compact');
legend_handles = gobjects(3,1);
for ib = 1:numel(cfg.N_BS_set)
    for it = 1:numel(cfg.Ntarget_set)
        nexttile; hold on; grid on;
        s = reshape(SINR5(ib,it,:),[],1);
        q = reshape(IoT95(ib,it,:),[],1);
        valid = isfinite(s) & isfinite(q);
        h1 = scatter(q(valid),s(valid),34,[0.00 0.45 0.74],'filled');
        valid_idx = find(valid);
        spread = 0;
        if ~isempty(valid_idx)
            spread = max(s(valid))-min(s(valid)) + max(q(valid))-min(q(valid));
        end
        if spread > 1e-9
            for k = 1:numel(valid_idx)
                imc = valid_idx(k);
                text(q(imc),s(imc),sprintf(' %d',imc),'FontSize',8, ...
                    'Color',[0.20 0.20 0.20]);
            end
        elseif ~isempty(valid_idx)
            text(q(valid_idx(1)),s(valid_idx(1)),'  all MC coincide', ...
                'FontSize',8,'Color',[0.20 0.20 0.20]);
        end
        bm = best_mc(ib,it);
        wm = worst_mc(ib,it);
        h2 = plot(q(bm),s(bm),'p','Color',[0.10 0.55 0.20], ...
            'MarkerFaceColor',[0.10 0.55 0.20],'MarkerSize',11);
        h3 = plot(q(wm),s(wm),'s','Color',[0.80 0.15 0.15], ...
            'MarkerFaceColor',[0.80 0.15 0.15],'MarkerSize',8);
        h0 = xline(0,'--','Color',[0.45 0.45 0.45]);
        h0.HandleVisibility = 'off';
        rho = NaN;
        if nnz(valid) >= 2
            C = corrcoef(q(valid),s(valid));
            rho = C(1,2);
        end
        if ib == 1 && it == 1
            legend_handles = [h1;h2;h3];
        end
        if isfinite(rho)
            corr_text = sprintf('%.3f',rho);
        else
            corr_text = 'N/A';
        end
        title(sprintf('N_{BS}=%d, N_T=%d, corr=%s', ...
            cfg.N_BS_set(ib),cfg.Ntarget_set(it),corr_text));
        if ib == numel(cfg.N_BS_set), xlabel('IoT95 / dB'); end
        if it == 1, ylabel('SINR5 / dB'); end
    end
end
lgd = legend(legend_handles,{'All MC','Best SINR5 MC','Worst SINR5 MC'}, ...
    'Orientation','horizontal');
lgd.Layout.Tile = 'south';
title(tl,'Paired schedule metrics: SINR5 versus IoT95 for each MC realization');
save_current_figure(cfg.fig_output_dir,'mc_sinr5_vs_iot95',cfg);
end

function plot_four_noise_case_comparison(CDF_ALL, cfg, scenario)
if ~cfg.save_fig, return; end
case_colors = [0.10 0.10 0.10; 0.00 0.45 0.74; 0.85 0.33 0.10; 0.64 0.08 0.18];
figure('Color','w','Position',[35 35 1550 980]);
tl = tiledlayout(numel(cfg.N_BS_set), numel(cfg.Ntarget_set), ...
    'TileSpacing','compact', 'Padding','compact');
legend_handles = gobjects(numel(scenario), 1);
for ib = 1:numel(cfg.N_BS_set)
    for it = 1:numel(cfg.Ntarget_set)
        nexttile; hold on; grid on;
        for iscn = 1:numel(scenario)
            x = sort(CDF_ALL{iscn}{ib,it}(:));
            if isempty(x), continue; end
            y = (1:numel(x)).' ./ numel(x);
            h = plot(x, y, 'Color', case_colors(iscn,:), 'LineWidth',1.7);
            if ib == 1 && it == 1
                legend_handles(iscn) = h;
            end
        end
        h5 = yline(0.05, ':', 'Color',[0.45 0.45 0.45]);
        h5.HandleVisibility = 'off';
        ylim([0 1]);
        title(sprintf('N_{BS}=%d, N_T=%d', cfg.N_BS_set(ib), cfg.Ntarget_set(it)));
        if ib == numel(cfg.N_BS_set), xlabel('SINR / dB'); end
        if it == 1, ylabel('CDF'); end
    end
end
valid = isgraphics(legend_handles);
lgd = legend(legend_handles(valid), {scenario(valid).label}, ...
    'Orientation','horizontal', 'Interpreter','none');
lgd.Layout.Tile = 'south';
title(tl, 'Four cumulative RD-noise cases: best-over-slot SINR CDF');
save_current_figure(cfg.fig_output_dir, 'cdf_four_noise_cases_9combos', cfg);
end

function plot_iot_case_comparison(IOT_ALL, cfg, scenario)
if ~cfg.save_fig, return; end
case_colors = [0.00 0.45 0.74; 0.85 0.33 0.10; 0.64 0.08 0.18];
case_styles = {'-', '--', ':'};
figure('Color','w','Position',[35 35 1550 980]);
tl = tiledlayout(numel(cfg.N_BS_set), numel(cfg.Ntarget_set), ...
    'TileSpacing','compact', 'Padding','compact');
legend_handles = gobjects(numel(scenario), 1);
for ib = 1:numel(cfg.N_BS_set)
    for it = 1:numel(cfg.Ntarget_set)
        nexttile; hold on; grid on;
        for iscn = 1:numel(scenario)
            x = sort(IOT_ALL{iscn}{ib,it}(:));
            if isempty(x), continue; end
            y = (1:numel(x)).' ./ numel(x);
            h = plot(x, y, 'Color', case_colors(iscn,:), ...
                'LineStyle', case_styles{iscn}, 'LineWidth',1.8);
            if ib == 1 && it == 1
                legend_handles(iscn) = h;
            end
        end
        h0 = xline(0, '--', 'Color',[0.35 0.35 0.35], 'LineWidth',1.2);
        h0.HandleVisibility = 'off';
        ylim([0 1]);
        title(sprintf('N_{BS}=%d, N_T=%d', cfg.N_BS_set(ib), cfg.Ntarget_set(it)));
        if ib == numel(cfg.N_BS_set), xlabel('IoT = 10log_{10}(I/N_{th}) / dB'); end
        if it == 1, ylabel('CDF'); end
    end
end
valid = isgraphics(legend_handles);
lgd = legend(legend_handles(valid), {scenario(valid).label}, ...
    'Orientation','horizontal', 'Interpreter','none');
lgd.Layout.Tile = 'south';
title(tl, ['Best-SINR-slot interference-to-thermal ratio: ' ...
    'IoT<0 dB means I<N_{th}; IoT=0 dB means I=N_{th}']);
save_current_figure(cfg.fig_output_dir, 'cdf_iot_three_thermal_cases_9combos', cfg);
end

function plot_nine_iot_cdf(IOT_CDF, cfg, scenario)
if ~cfg.save_fig, return; end
figure('Color','w','Position',[90 90 1120 760]);
tiledlayout(2, 1, 'TileSpacing','compact', 'Padding','compact');
nexttile(1); hold on; grid on;
colors = lines(numel(cfg.N_BS_set));
styles = {'-', '--', ':'};
q95_vals = nan(numel(cfg.N_BS_set), numel(cfg.Ntarget_set));
bar_labels = strings(numel(cfg.N_BS_set) * numel(cfg.Ntarget_set), 1);
bar_vals = nan(numel(bar_labels), 1);
ibar = 0;
for ibs = 1:numel(cfg.N_BS_set)
    for it = 1:numel(cfg.Ntarget_set)
        x = sort(IOT_CDF{ibs,it}(:));
        ibar = ibar + 1;
        bar_labels(ibar) = sprintf('%d/%d', cfg.N_BS_set(ibs), cfg.Ntarget_set(it));
        if isempty(x), continue; end
        y = (1:numel(x)).' ./ numel(x);
        q95_vals(ibs,it) = prctile(x, 95);
        bar_vals(ibar) = q95_vals(ibs,it);
        plot(x, y, 'Color', colors(ibs,:), 'LineStyle', styles{it}, ...
            'LineWidth',1.8, 'DisplayName', sprintf('N_{BS}=%d, N_T=%d', ...
            cfg.N_BS_set(ibs), cfg.Ntarget_set(it)));
    end
end
h95 = yline(0.95, 'r-', '95% percentile', 'LineWidth',1.4, ...
    'LabelHorizontalAlignment','left', 'LabelVerticalAlignment','bottom');
h95.HandleVisibility = 'off';
h0 = xline(0, '--', 'Color',[0.35 0.35 0.35], 'LineWidth',1.2);
h0.HandleVisibility = 'off';
xlabel('Best-SINR-slot IoT = 10log_{10}(I/N_{th}) / dB');
ylabel('CDF');
title(sprintf('Multi-BS sector-1 best-receiver IoT CDF: %s', ...
    scenario.label), 'Interpreter','none');
legend('Location','bestoutside');

nexttile(2); hold on; grid on;
b = bar(bar_vals, 'FaceColor','flat');
for ib = 1:numel(cfg.N_BS_set)
    for it = 1:numel(cfg.Ntarget_set)
        idx = (ib - 1) * numel(cfg.Ntarget_set) + it;
        b.CData(idx,:) = colors(ib,:);
    end
end
xticks(1:numel(bar_labels));
xticklabels(bar_labels);
xtickangle(35);
ylabel('95% IoT / dB');
xlabel('N_{BS}/N_T');
title('95% percentile comparison (lower is better)');
h0 = yline(0, '--', 'I=N_{th}', 'Color',[0.35 0.35 0.35], ...
    'LabelHorizontalAlignment','left');
h0.HandleVisibility = 'off';
for k = 1:numel(bar_vals)
    if isfinite(bar_vals(k))
        text(k, bar_vals(k), sprintf('%.1f', bar_vals(k)), ...
            'HorizontalAlignment','center', 'VerticalAlignment','bottom', 'FontSize',8);
    end
end
save_current_figure(cfg.fig_output_dir, ...
    sprintf('iot_%s_cdf_p95_9combos', scenario.name), cfg);
end

function plot_nine_cdf(CDF, cfg, scenario)
if ~cfg.save_fig, return; end
figure('Color','w','Position',[90 90 1120 760]);
tiledlayout(2, 1, 'TileSpacing','compact', 'Padding','compact');
nexttile(1); hold on; grid on;
colors = lines(numel(cfg.N_BS_set));
styles = {'-', '--', ':'};
q5_vals = nan(numel(cfg.N_BS_set), numel(cfg.Ntarget_set));
bar_labels = strings(numel(cfg.N_BS_set) * numel(cfg.Ntarget_set), 1);
bar_vals = nan(numel(bar_labels), 1);
ibar = 0;
for ibs = 1:numel(cfg.N_BS_set)
    for it = 1:numel(cfg.Ntarget_set)
        x = sort(CDF{ibs,it}(:));
        ibar = ibar + 1;
        bar_labels(ibar) = sprintf('%d/%d', cfg.N_BS_set(ibs), cfg.Ntarget_set(it));
        if isempty(x), continue; end
        y = (1:numel(x)).' ./ numel(x);
        q5_vals(ibs,it) = prctile(x, 5);
        bar_vals(ibar) = q5_vals(ibs,it);
        plot(x, y, 'Color', colors(ibs,:), 'LineStyle', styles{it}, ...
            'LineWidth', 1.8, 'DisplayName', sprintf('N_{BS}=%d, N_T=%d', ...
            cfg.N_BS_set(ibs), cfg.Ntarget_set(it)));
    end
end
h5 = yline(0.05, 'r-', '5% percentile', 'LineWidth',1.4, ...
    'LabelHorizontalAlignment','left', 'LabelVerticalAlignment','bottom');
h5.HandleVisibility = 'off';
xlabel('Best-over-slot SINR / dB');
ylabel('CDF');
title(sprintf('Multi-BS sector-1 best-receiver SINR CDF: %s', scenario.label), 'Interpreter','none');
legend('Location','bestoutside');

nexttile(2); hold on; grid on;
b = bar(bar_vals, 'FaceColor','flat');
for ib = 1:numel(cfg.N_BS_set)
    for it = 1:numel(cfg.Ntarget_set)
        idx = (ib - 1) * numel(cfg.Ntarget_set) + it;
        b.CData(idx,:) = colors(ib,:);
    end
end
xticks(1:numel(bar_labels));
xticklabels(bar_labels);
xtickangle(35);
ylabel('5% SINR / dB');
xlabel('N_{BS}/N_T');
title('5% percentile comparison');
for k = 1:numel(bar_vals)
    if isfinite(bar_vals(k))
        text(k, bar_vals(k), sprintf('%.1f', bar_vals(k)), ...
            'HorizontalAlignment','center', 'VerticalAlignment','bottom', 'FontSize',8);
    end
end
save_current_figure(cfg.fig_output_dir, sprintf('cdf_%s_9combos', scenario.name), cfg);
end

function save_current_figure(outdir, name, cfg)
if ~cfg.save_fig, return; end
saveas(gcf, fullfile(outdir, [name '.png']));
savefig(gcf, fullfile(outdir, [name '.fig']));
close(gcf);
end

function y = pow2db_safe(x)
y = 10*log10(max(x, realmin));
end

function u = unit_vec(v)
nv = norm(v);
if nv < realmin
    u = zeros(size(v));
else
    u = v ./ nv;
end
end
