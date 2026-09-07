"""无位置先验盲搜索的 Torch/CUDA 物理模型组件。"""

import math
from pathlib import Path
from dataclasses import dataclass

import numpy as np
from openpyxl import load_workbook
from scipy.io import loadmat
import torch

from blind_search_environment import (
    BlindSearchConfig,
    PrivilegedScanEvaluation,
    ScanFeedback,
)


@dataclass(frozen=True)
class SceneHardwareImpairments:
    """一个 512 时隙场景内保持不变的逐站逐阵元复幅相误差。"""

    tx_element: torch.Tensor
    tx_channel: torch.Tensor
    rx_element: torch.Tensor
    rx_channel: torch.Tensor

    @property
    def tx_array(self) -> torch.Tensor:
        """返回发射阵元误差和通道误差的复数乘积。"""
        return self.tx_element * self.tx_channel

    @property
    def rx_array(self) -> torch.Tensor:
        """返回接收阵元误差和通道误差的复数乘积。"""
        return self.rx_element * self.rx_channel

    @classmethod
    def sample(
        cls,
        config: BlindSearchConfig,
        seed: int,
        device: str | torch.device = "cpu",
    ) -> "SceneHardwareImpairments":
        """按给定场景种子采样四组相互独立的复高斯幅相误差。"""
        target_device = torch.device(device)
        generator = torch.Generator(device=target_device).manual_seed(seed)
        shape = (
            config.num_base_stations,
            config.array_horizontal * config.array_vertical,
        )

        def draw(amplitude_std_db: float, phase_std_deg: float) -> torch.Tensor:
            amplitude_error_db = amplitude_std_db * torch.randn(
                shape,
                generator=generator,
                dtype=torch.float32,
                device=target_device,
            )
            phase_error_rad = math.radians(phase_std_deg) * torch.randn(
                shape,
                generator=generator,
                dtype=torch.float32,
                device=target_device,
            )
            amplitude = torch.pow(10.0, amplitude_error_db / 20.0)
            return amplitude * torch.exp(1j * phase_error_rad)

        return cls(
            tx_element=draw(
                config.element_amplitude_error_std_db,
                config.element_phase_error_std_deg,
            ),
            tx_channel=draw(
                config.channel_amplitude_error_std_db,
                config.channel_phase_error_std_deg,
            ),
            rx_element=draw(
                config.element_amplitude_error_std_db,
                config.element_phase_error_std_deg,
            ),
            rx_channel=draw(
                config.channel_amplitude_error_std_db,
                config.channel_phase_error_std_deg,
            ),
        )


@dataclass(frozen=True)
class WienerKernel:
    """一组发射站—接收站链路在当前时隙的相干项与二维泄漏核。"""

    coherent_gain: torch.Tensor
    residual: torch.Tensor


@dataclass(frozen=True)
class WienerSlotPhase:
    """一个时隙内按快时间采样和脉冲排列的 Tx/Rx 相位轨迹。"""

    tx_phase_rad: torch.Tensor
    rx_phase_rad: torch.Tensor

    def kernel(
        self,
        tx_station_indices: torch.Tensor,
        rx_station_indices: torch.Tensor,
    ) -> WienerKernel:
        """按需计算指定站对的归一化二维 FFT 泄漏核。"""
        device = self.tx_phase_rad.device
        tx_indices = torch.as_tensor(
            tx_station_indices,
            dtype=torch.int64,
            device=device,
        ).reshape(-1)
        rx_indices = torch.as_tensor(
            rx_station_indices,
            dtype=torch.int64,
            device=device,
        ).reshape(-1)
        if tx_indices.shape != rx_indices.shape:
            raise ValueError("维纳核的发射站和接收站索引数量必须一致")
        station_count = len(self.tx_phase_rad)
        if torch.any(
            (tx_indices < 0)
            | (tx_indices >= station_count)
            | (rx_indices < 0)
            | (rx_indices >= station_count)
        ):
            raise ValueError("维纳核查询包含无效基站索引")

        phasor = torch.exp(
            1j
            * (
                self.tx_phase_rad[tx_indices]
                - self.rx_phase_rad[rx_indices]
            )
        )
        coherent_gain = phasor.mean(dim=(-2, -1))
        residual = torch.fft.fftshift(
            torch.fft.fft2(phasor, dim=(-2, -1))
            / (phasor.shape[-2] * phasor.shape[-1]),
            dim=(-2, -1),
        )
        residual = residual.clone()
        residual[
            :,
            residual.shape[-2] // 2,
            residual.shape[-1] // 2,
        ] = 0.0
        return WienerKernel(
            coherent_gain=coherent_gain,
            residual=residual,
        )


class WienerPhaseNoise:
    """跨时隙连续演化、按需产生二维泄漏核的维纳相位过程。"""

    def __init__(
        self,
        config: BlindSearchConfig,
        fast_time_samples: int,
        seed: int,
        device: str | torch.device = "cpu",
    ):
        if fast_time_samples <= 0:
            raise ValueError("快时间采样数必须为正整数")
        self.config = config
        self.fast_time_samples = int(fast_time_samples)
        self.device = torch.device(device)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self._tx_last_phase = torch.zeros(
            config.num_base_stations,
            dtype=torch.float32,
            device=self.device,
        )
        self._rx_last_phase = torch.zeros_like(self._tx_last_phase)
        self.slot_index = 0

    def advance_slot(self) -> WienerSlotPhase:
        """生成下一时隙相位轨迹，并保留末相位供后续时隙连续演化。"""
        sample_count = (
            self.fast_time_samples * self.config.coherent_pulses
        )
        shape = (self.config.num_base_stations, sample_count)

        def advance(
            last_phase: torch.Tensor,
            increment_variance: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            increments = math.sqrt(increment_variance) * torch.randn(
                shape,
                generator=self.generator,
                dtype=torch.float32,
                device=self.device,
            )
            flat_phase = last_phase[:, None] + torch.cumsum(
                increments,
                dim=1,
            )
            phase_grid = flat_phase.reshape(
                self.config.num_base_stations,
                self.config.coherent_pulses,
                self.fast_time_samples,
            )
            return phase_grid, flat_phase[:, -1]

        tx_phase, self._tx_last_phase = advance(
            self._tx_last_phase,
            self.config.wiener_tx_increment_variance,
        )
        rx_phase, self._rx_last_phase = advance(
            self._rx_last_phase,
            self.config.wiener_rx_increment_variance,
        )
        self.slot_index += 1
        return WienerSlotPhase(
            tx_phase_rad=tx_phase,
            rx_phase_rad=rx_phase,
        )


@dataclass(frozen=True)
class RangeDopplerParameters:
    """尚未最终确认、必须显式提供的 LFM 距离—多普勒处理参数。"""

    chirp_duration_s: float
    fast_time_samples: int


@dataclass(frozen=True)
class DiffuseMultipathParameters:
    """父路径周围双边弥散延迟簇的统计参数。"""

    seed: int = 20260825
    tap_oversample: int = 4
    target_eta_db: float = 0.0
    target_reference_eq_range_m: float = 200.0
    target_reference_power_db: float = -20.0
    target_tail_halfspan_eq_range_m: float = 300.0
    direct_eta_db: float = 0.0
    direct_reference_eq_range_m: float = 200.0
    direct_reference_power_db: float = -20.0
    direct_tail_halfspan_eq_range_m: float = 300.0


class LFMRangeDopplerProcessor:
    """实现 MATLAB 参考公式中的 LFM 距离—多普勒复模糊函数。"""

    def __init__(
        self,
        config: BlindSearchConfig,
        parameters: RangeDopplerParameters,
        device: str | torch.device = "cpu",
    ):
        if parameters.chirp_duration_s <= 0.0:
            raise ValueError("LFM 脉宽必须为正数")
        if parameters.fast_time_samples <= 0:
            raise ValueError("快时间采样数必须为正整数")
        self.config = config
        self.parameters = parameters
        self.device = torch.device(device)

    def clean_response(
        self,
        delay_offset_s: torch.Tensor,
        doppler_offset_hz: torch.Tensor,
    ) -> torch.Tensor:
        """返回不含相位噪声的归一化复距离—多普勒响应。"""
        delay, doppler = torch.broadcast_tensors(
            torch.as_tensor(
                delay_offset_s,
                dtype=torch.float32,
                device=self.device,
            ),
            torch.as_tensor(
                doppler_offset_hz,
                dtype=torch.float32,
                device=self.device,
            ),
        )
        duration = self.parameters.chirp_duration_s
        chirp_rate = self.config.bandwidth_hz / duration
        overlap = torch.clamp(duration - torch.abs(delay), min=0.0)
        range_argument = (doppler + chirp_rate * delay) * overlap
        range_amplitude = (
            overlap / duration
        ) * torch.abs(torch.sinc(range_argument))

        doppler_argument = (
            doppler * self.config.pulse_repetition_interval_s
        )
        denominator = torch.sin(math.pi * doppler_argument)
        numerator = torch.sin(
            math.pi * self.config.coherent_pulses * doppler_argument
        )
        doppler_amplitude = torch.where(
            torch.abs(denominator) > 1e-7,
            torch.abs(
                numerator
                / (self.config.coherent_pulses * denominator)
            ),
            torch.ones_like(denominator),
        )
        phase = (
            math.pi * (doppler + chirp_rate * delay) * overlap
            + math.pi
            * (self.config.coherent_pulses - 1)
            * doppler
            * self.config.pulse_repetition_interval_s
        )
        response = (
            range_amplitude
            * doppler_amplitude
            * torch.exp(1j * phase)
        )
        return torch.where(
            overlap > 0.0,
            response,
            torch.zeros_like(response),
        )

    def response(
        self,
        delay_offset_s: torch.Tensor,
        doppler_offset_hz: torch.Tensor,
        wiener_kernel: WienerKernel,
    ) -> torch.Tensor:
        """叠加相干主响应与当前时隙维纳二维频谱泄漏。"""
        path_count = torch.broadcast_shapes(
            torch.as_tensor(delay_offset_s).shape,
            torch.as_tensor(doppler_offset_hz).shape,
        )[0]
        return self.response_for_station_pairs(
            delay_offset_s=delay_offset_s,
            doppler_offset_hz=doppler_offset_hz,
            pair_kernel=wiener_kernel,
            path_pair_indices=torch.arange(
                path_count,
                dtype=torch.int64,
                device=self.device,
            ),
        )

    def response_for_station_pairs(
        self,
        delay_offset_s: torch.Tensor,
        doppler_offset_hz: torch.Tensor,
        pair_kernel: WienerKernel,
        path_pair_indices: torch.Tensor,
    ) -> torch.Tensor:
        """从共享站对核中按路径索引直接读取泄漏格点，避免复制整核。"""
        delay, doppler = torch.broadcast_tensors(
            torch.as_tensor(
                delay_offset_s,
                dtype=torch.float32,
                device=self.device,
            ),
            torch.as_tensor(
                doppler_offset_hz,
                dtype=torch.float32,
                device=self.device,
            ),
        )
        if delay.ndim == 0:
            delay = delay.reshape(1)
            doppler = doppler.reshape(1)
        path_count = delay.shape[0]
        coherent = pair_kernel.coherent_gain.to(self.device)
        residual = pair_kernel.residual.to(self.device)
        expected_trailing_shape = (
            self.config.coherent_pulses,
            self.parameters.fast_time_samples,
        )
        if residual.ndim != 3 or residual.shape[1:] != expected_trailing_shape:
            raise ValueError("维纳泄漏核尺寸与距离—多普勒配置不一致")
        if coherent.shape != (len(residual),):
            raise ValueError("维纳相干增益数量必须与共享站对核数量一致")
        pair_indices = torch.as_tensor(
            path_pair_indices,
            dtype=torch.int64,
            device=self.device,
        ).reshape(-1)
        if pair_indices.shape != (path_count,):
            raise ValueError("路径站对索引数量必须与路径数量一致")
        if torch.any((pair_indices < 0) | (pair_indices >= len(residual))):
            raise ValueError("路径包含无效的维纳站对索引")

        clean = self.clean_response(delay, doppler)
        coherent_shape = (path_count,) + (1,) * (delay.ndim - 1)
        coherent_response = coherent[pair_indices].reshape(
            coherent_shape
        ) * clean

        range_offset = torch.round(
            -delay * self.config.bandwidth_hz
        ).to(torch.int64)
        doppler_offset = torch.round(
            -doppler
            * self.config.coherent_pulses
            * self.config.pulse_repetition_interval_s
        ).to(torch.int64)
        range_index = (
            self.parameters.fast_time_samples // 2 + range_offset
        )
        doppler_index = (
            self.config.coherent_pulses // 2 + doppler_offset
        )
        valid = (
            (range_index >= 0)
            & (range_index < self.parameters.fast_time_samples)
            & (doppler_index >= 0)
            & (doppler_index < self.config.coherent_pulses)
        )
        pair_index_shape = (path_count,) + (1,) * (delay.ndim - 1)
        pair_index = pair_indices.reshape(pair_index_shape).expand(delay.shape)
        leakage = residual[
            pair_index,
            doppler_index.clamp(0, self.config.coherent_pulses - 1),
            range_index.clamp(0, self.parameters.fast_time_samples - 1),
        ]
        return coherent_response + torch.where(
            valid,
            leakage,
            torch.zeros_like(leakage),
        )


@dataclass(frozen=True)
class RangeDopplerLinkParameters:
    """必须显式提供的距离—多普勒链路预算和路径损耗参数。"""

    transmit_power_w: float
    radar_cross_section_m2: float
    noise_power_w: float
    range_doppler: RangeDopplerParameters
    self_path_extra_loss: float
    direct_path_extra_loss: float
    bistatic_path_extra_loss: float
    iot_floor_db: float
    array_peak_gain_db: float | None = None
    diffuse_multipath: DiffuseMultipathParameters | None = None


@dataclass(frozen=True)
class RangeDopplerInterferenceResult:
    """每个目标在当前负责基站检测单元内的功率分解。"""

    signal_power_w: torch.Tensor
    self_interference_power_w: torch.Tensor
    direct_interference_power_w: torch.Tensor
    bistatic_interference_power_w: torch.Tensor
    phase_noise_interference_power_w: torch.Tensor
    thermal_noise_power_w: torch.Tensor
    sinr_linear: torch.Tensor
    iot_db: torch.Tensor


class RangeDopplerInterferenceModel:
    """按动态负责基站计算当前动作下的距离—多普勒功率分解。"""

    def __init__(
        self,
        config: BlindSearchConfig,
        pattern_path: str | Path,
        parameters: RangeDopplerLinkParameters,
        hardware: SceneHardwareImpairments,
        device: str | torch.device = "cpu",
    ):
        positive_values = (
            parameters.transmit_power_w,
            parameters.radar_cross_section_m2,
            parameters.noise_power_w,
            parameters.self_path_extra_loss,
            parameters.direct_path_extra_loss,
            parameters.bistatic_path_extra_loss,
        )
        if min(positive_values) <= 0.0:
            raise ValueError("链路功率、RCS、噪声和路径附加损耗必须为正数")
        self.config = config
        self.parameters = parameters
        self.hardware = hardware
        self.device = torch.device(device)
        self.pattern = PhysicalBeamPattern(
            config,
            pattern_path,
            device=self.device,
            peak_power_gain_db=parameters.array_peak_gain_db,
        )
        self.processor = LFMRangeDopplerProcessor(
            config,
            parameters.range_doppler,
            device=self.device,
        )
        self._diffuse_profiles = self._build_diffuse_profiles()

    def evaluate(
        self,
        target_positions_m: torch.Tensor,
        target_velocities_mps: torch.Tensor,
        base_station_positions_m: torch.Tensor,
        responsible_base_stations: torch.Tensor,
        actions: torch.Tensor,
        wiener_slot: WienerSlotPhase,
    ) -> RangeDopplerInterferenceResult:
        """计算目标自回波、各类干扰、热噪声、SINR 和 IoT。"""
        targets = torch.as_tensor(
            target_positions_m,
            dtype=torch.float32,
            device=self.device,
        )
        velocities = torch.as_tensor(
            target_velocities_mps,
            dtype=torch.float32,
            device=self.device,
        )
        base_stations = torch.as_tensor(
            base_station_positions_m,
            dtype=torch.float32,
            device=self.device,
        )
        responsible = torch.as_tensor(
            responsible_base_stations,
            dtype=torch.int64,
            device=self.device,
        )
        actions = torch.as_tensor(
            actions,
            dtype=torch.int64,
            device=self.device,
        )
        target_count = len(targets)
        station_count = len(base_stations)
        if targets.shape != (target_count, 3):
            raise ValueError("目标位置必须具有形状 (目标数, 3)")
        if velocities.shape != targets.shape:
            raise ValueError("目标速度必须与目标位置形状一致")
        if responsible.shape != (target_count,):
            raise ValueError("负责基站索引必须与目标数量一致")
        if actions.shape != (station_count,):
            raise ValueError("动作数量必须与基站数量一致")
        if station_count > self.config.num_base_stations:
            raise ValueError("输入基站数量超过已采样硬件状态")
        if torch.any((responsible < 0) | (responsible >= station_count)):
            raise ValueError("每个目标必须具有有效的唯一负责基站")

        pair_tx = torch.arange(
            station_count,
            device=self.device,
        ).repeat_interleave(station_count)
        pair_rx = torch.arange(
            station_count,
            device=self.device,
        ).repeat(station_count)
        pair_kernel = wiener_slot.kernel(pair_tx, pair_rx)

        zero = torch.zeros(
            target_count,
            dtype=torch.float32,
            device=self.device,
        )
        signal_power = zero.clone()
        self_interference = zero.clone()
        direct_interference = zero.clone()
        bistatic_interference = zero.clone()
        phase_noise_interference = zero.clone()
        thermal_noise = zero.clone()

        wavelength = (
            self.config.speed_of_light_mps
            / self.config.carrier_frequency_hz
        )
        target_station_cache = self._build_target_station_cache(
            targets,
            base_stations,
            actions,
        )
        for receiver in range(station_count):
            observed_targets = torch.nonzero(
                responsible == receiver,
                as_tuple=False,
            ).reshape(-1)
            if len(observed_targets) == 0:
                continue
            self_paths = self._build_self_paths(
                targets,
                velocities,
                base_stations,
                actions,
                receiver,
                wavelength,
                target_station_cache,
            )
            cell_delay = self_paths["delay"][observed_targets]
            cell_doppler = self_paths["doppler"][observed_targets]
            direct_paths = self._build_direct_paths(
                base_stations,
                actions,
                receiver,
                wavelength,
            )
            bistatic_paths = self._build_bistatic_paths(
                targets,
                velocities,
                base_stations,
                actions,
                receiver,
                wavelength,
                target_station_cache,
            )
            path_groups = (self_paths, direct_paths, bistatic_paths)
            path_categories = torch.cat(
                [
                    torch.full(
                        (len(paths["amplitude"]),),
                        category,
                        dtype=torch.int64,
                        device=self.device,
                    )
                    for category, paths in enumerate(path_groups)
                ]
            )
            clean_sums, total_leakage = self._sum_paths_to_cells(
                amplitude=torch.cat(
                    [paths["amplitude"] for paths in path_groups]
                ),
                delay=torch.cat([paths["delay"] for paths in path_groups]),
                doppler=torch.cat(
                    [paths["doppler"] for paths in path_groups]
                ),
                tx_stations=torch.cat(
                    [paths["tx_station"] for paths in path_groups]
                ),
                path_categories=path_categories,
                category_count=3,
                receiver=receiver,
                cell_delay=cell_delay,
                cell_doppler=cell_doppler,
                pair_kernel=pair_kernel,
                station_count=station_count,
            )
            pair_index = receiver * station_count + receiver
            desired_delay = torch.zeros(
                len(observed_targets), dtype=torch.float32, device=self.device
            )
            desired_category = torch.zeros(
                len(observed_targets), dtype=torch.int64, device=self.device
            )
            desired_amplitude = (
                self_paths["amplitude"][observed_targets]
                * pair_kernel.coherent_gain[pair_index]
                * (
                    torch.ones_like(desired_delay, dtype=torch.complex64)
                    + self._diffuse_response(
                        desired_delay,
                        desired_delay,
                        desired_category,
                    )
                )
            )
            signal_power[observed_targets] = torch.abs(
                desired_amplitude
            ) ** 2
            self_interference[observed_targets] = torch.abs(
                clean_sums[0] - desired_amplitude
            ) ** 2
            direct_interference[observed_targets] = torch.abs(
                clean_sums[1]
            ) ** 2
            bistatic_interference[observed_targets] = torch.abs(
                clean_sums[2]
            ) ** 2
            phase_noise_interference[observed_targets] = torch.abs(
                total_leakage
            ) ** 2
            thermal_noise[observed_targets] = self._receiver_noise_power(
                receiver,
                actions[receiver],
            )

        total_interference = (
            self_interference
            + direct_interference
            + bistatic_interference
            + phase_noise_interference
        )
        denominator = total_interference + thermal_noise
        sinr = signal_power / torch.clamp(
            denominator,
            min=torch.finfo(torch.float32).tiny,
        )
        iot_ratio = total_interference / torch.clamp(
            thermal_noise,
            min=torch.finfo(torch.float32).tiny,
        )
        iot_db = torch.maximum(
            10.0
            * torch.log10(
                torch.clamp(
                    iot_ratio,
                    min=10.0 ** (self.parameters.iot_floor_db / 10.0),
                )
            ),
            torch.full_like(iot_ratio, self.parameters.iot_floor_db),
        )
        return RangeDopplerInterferenceResult(
            signal_power_w=signal_power,
            self_interference_power_w=self_interference,
            direct_interference_power_w=direct_interference,
            bistatic_interference_power_w=bistatic_interference,
            phase_noise_interference_power_w=phase_noise_interference,
            thermal_noise_power_w=thermal_noise,
            sinr_linear=sinr,
            iot_db=iot_db,
        )

    def _build_diffuse_profiles(self) -> dict[str, dict[str, torch.Tensor]]:
        """预计算可快速查询的双边弥散尾迹；关闭时保持旧模型完全不变。"""
        diffuse = self.parameters.diffuse_multipath
        if diffuse is None:
            return {}
        if diffuse.tap_oversample <= 0:
            raise ValueError("弥散多径抽头过采样倍数必须为正整数")
        specifications = {
            "target": (
                diffuse.target_eta_db,
                diffuse.target_reference_eq_range_m,
                diffuse.target_reference_power_db,
                diffuse.target_tail_halfspan_eq_range_m,
                diffuse.seed + 500000,
            ),
            # MATLAB 网络模型按站对产生不同 realization。训练模型为避免保存
            # 19x19 份大型二维查表，使用一份固定的直达环境 realization；
            # 总功率、PDP、双边半宽和各站的波束/相干增益仍分别计算。
            "direct": (
                diffuse.direct_eta_db,
                diffuse.direct_reference_eq_range_m,
                diffuse.direct_reference_power_db,
                diffuse.direct_tail_halfspan_eq_range_m,
                diffuse.seed + 200201,
            ),
        }
        profiles: dict[str, dict[str, torch.Tensor]] = {}
        for name, specification in specifications.items():
            profiles[name] = self._make_diffuse_lookup(*specification)
        return profiles

    def _make_diffuse_lookup(
        self,
        eta_db: float,
        reference_eq_range_m: float,
        reference_power_db: float,
        tail_halfspan_eq_range_m: float,
        seed: int,
    ) -> dict[str, torch.Tensor]:
        """按 MATLAB V2 的指数 PDP 和复高斯抽头生成距离—多普勒尾迹。"""
        if (
            reference_eq_range_m <= 0.0
            or reference_power_db >= 0.0
            or tail_halfspan_eq_range_m <= 0.0
        ):
            raise ValueError("弥散尾迹必须满足Rref>0、Aref<0且半宽>0")
        diffuse = self.parameters.diffuse_multipath
        assert diffuse is not None
        speed_of_light = self.config.speed_of_light_mps
        tap_step_s = 1.0 / (
            diffuse.tap_oversample * self.config.bandwidth_hz
        )
        halfspan_s = 2.0 * tail_halfspan_eq_range_m / speed_of_light
        taps_per_side = int(math.ceil(halfspan_s / tap_step_s))
        positive_delay = np.arange(1, taps_per_side + 1, dtype=np.float64) * tap_step_s
        tap_delay = np.concatenate((-positive_delay[::-1], positive_delay))
        decay_s = -(2.0 * reference_eq_range_m / speed_of_light) / math.log(
            10.0 ** (reference_power_db / 10.0)
        )
        weight = np.exp(-np.abs(tap_delay) / decay_s)
        weight /= np.sum(weight)
        random = np.random.RandomState(int(seed))
        xi = (
            random.standard_normal(len(tap_delay))
            + 1j * random.standard_normal(len(tap_delay))
        ) / math.sqrt(2.0)
        coefficient = (
            np.sqrt(10.0 ** (eta_db / 10.0) * weight)
            * xi
            * np.exp(
                -1j
                * 2.0
                * math.pi
                * self.config.carrier_frequency_hz
                * tap_delay
            )
        )

        duration = self.parameters.range_doppler.chirp_duration_s
        lookup_halfspan_s = duration + halfspan_s
        grid_half = int(math.ceil(lookup_halfspan_s / tap_step_s))
        delay_grid = (
            torch.arange(
                -grid_half,
                grid_half + 1,
                dtype=torch.float32,
                device=self.device,
            )
            * tap_step_s
        )
        wavelength = (
            self.config.speed_of_light_mps / self.config.carrier_frequency_hz
        )
        doppler_step_hz = 1.0 / (
            self.config.coherent_pulses
            * self.config.pulse_repetition_interval_s
        )
        doppler_extent_hz = (
            4.0 * self.config.assumed_target_speed_max_mps / wavelength
        )
        doppler_half = int(math.ceil(doppler_extent_hz / doppler_step_hz))
        doppler_grid = (
            torch.arange(
                -doppler_half,
                doppler_half + 1,
                dtype=torch.float32,
                device=self.device,
            )
            * doppler_step_hz
        )
        with torch.no_grad():
            base_response = self.processor.clean_response(
                delay_grid[None, :],
                doppler_grid[:, None],
            )
            tap_shift = np.rint(tap_delay / tap_step_s).astype(np.int64)
            minimum_shift = int(tap_shift.min())
            maximum_shift = int(tap_shift.max())
            fir = torch.zeros(
                maximum_shift - minimum_shift + 1,
                dtype=torch.complex64,
                device=self.device,
            )
            fir[
                torch.as_tensor(
                    tap_shift - minimum_shift,
                    dtype=torch.int64,
                    device=self.device,
                )
            ] = torch.as_tensor(
                coefficient,
                dtype=torch.complex64,
                device=self.device,
            )
            convolution_length = base_response.shape[1] + len(fir) - 1
            fft_length = 1 << (convolution_length - 1).bit_length()
            convolved = torch.fft.ifft(
                torch.fft.fft(base_response, n=fft_length, dim=1)
                * torch.fft.fft(torch.flip(fir, dims=(0,)), n=fft_length)[None, :],
                dim=1,
            )
            tail_response = convolved[
                :,
                maximum_shift : maximum_shift + base_response.shape[1],
            ].to(torch.complex64)
        return {
            "response": tail_response,
            "delay_min_s": delay_grid[0],
            "delay_step_s": torch.tensor(tap_step_s, device=self.device),
            "doppler_min_hz": doppler_grid[0],
            "doppler_step_hz": torch.tensor(doppler_step_hz, device=self.device),
            "realized_eta_linear": torch.tensor(
                float(np.sum(np.abs(coefficient) ** 2)),
                dtype=torch.float32,
                device=self.device,
            ),
        }

    def _diffuse_response(
        self,
        delay_offset_s: torch.Tensor,
        doppler_offset_hz: torch.Tensor,
        path_categories: torch.Tensor,
    ) -> torch.Tensor:
        """线性插值预计算尾迹；type 1/3 共用目标尾迹，type 2 用直达尾迹。"""
        delay, doppler = torch.broadcast_tensors(delay_offset_s, doppler_offset_hz)
        result = torch.zeros(delay.shape, dtype=torch.complex64, device=self.device)
        if not self._diffuse_profiles:
            return result
        category_shape = (len(path_categories),) + (1,) * (delay.ndim - 1)
        categories = path_categories.reshape(category_shape).expand(delay.shape)
        for name, category_mask in (
            ("target", (categories == 0) | (categories == 2)),
            ("direct", categories == 1),
        ):
            if not torch.any(category_mask):
                continue
            profile = self._diffuse_profiles[name]
            table = profile["response"]
            delay_coordinate = (
                delay - profile["delay_min_s"]
            ) / profile["delay_step_s"]
            delay_lower = torch.floor(delay_coordinate).to(torch.int64)
            delay_fraction = delay_coordinate - delay_lower
            doppler_index = torch.round(
                (doppler - profile["doppler_min_hz"])
                / profile["doppler_step_hz"]
            ).to(torch.int64)
            valid = (
                category_mask
                & (delay_lower >= 0)
                & (delay_lower + 1 < table.shape[1])
                & (doppler_index >= 0)
                & (doppler_index < table.shape[0])
            )
            if not torch.any(valid):
                continue
            row = doppler_index[valid]
            column = delay_lower[valid]
            fraction = delay_fraction[valid]
            result[valid] = (
                table[row, column] * (1.0 - fraction)
                + table[row, column + 1] * fraction
            )
        return result

    def evaluate_candidate_matrix(
        self,
        target_positions_m: torch.Tensor,
        target_velocities_mps: torch.Tensor,
        base_station_positions_m: torch.Tensor,
        candidate_mask: torch.Tensor,
        actions: torch.Tensor,
        wiener_slot: WienerSlotPhase,
    ) -> RangeDopplerInterferenceResult:
        """一次计算全部目标—候选接收站对，避免按候选排名重复建模。"""
        targets = torch.as_tensor(
            target_positions_m,
            dtype=torch.float32,
            device=self.device,
        )
        velocities = torch.as_tensor(
            target_velocities_mps,
            dtype=torch.float32,
            device=self.device,
        )
        base_stations = torch.as_tensor(
            base_station_positions_m,
            dtype=torch.float32,
            device=self.device,
        )
        candidates = torch.as_tensor(
            candidate_mask,
            dtype=torch.bool,
            device=self.device,
        )
        actions = torch.as_tensor(
            actions,
            dtype=torch.int64,
            device=self.device,
        )
        target_count = len(targets)
        station_count = len(base_stations)
        if targets.shape != (target_count, 3):
            raise ValueError("目标位置必须具有形状 (目标数, 3)")
        if velocities.shape != targets.shape:
            raise ValueError("目标速度必须与目标位置形状一致")
        if candidates.shape != (target_count, station_count):
            raise ValueError("候选站掩码必须具有形状 (目标数, 基站数)")
        if actions.shape != (station_count,):
            raise ValueError("动作数量必须与基站数量一致")
        if station_count > self.config.num_base_stations:
            raise ValueError("输入基站数量超过已采样硬件状态")

        pair_tx = torch.arange(
            station_count,
            device=self.device,
        ).repeat_interleave(station_count)
        pair_rx = torch.arange(
            station_count,
            device=self.device,
        ).repeat(station_count)
        pair_kernel = wiener_slot.kernel(pair_tx, pair_rx)

        output_shape = (target_count, station_count)
        zero = torch.zeros(
            output_shape,
            dtype=torch.float32,
            device=self.device,
        )
        signal_power = zero.clone()
        self_interference = zero.clone()
        direct_interference = zero.clone()
        bistatic_interference = zero.clone()
        phase_noise_interference = zero.clone()
        thermal_noise = zero.clone()

        wavelength = (
            self.config.speed_of_light_mps
            / self.config.carrier_frequency_hz
        )
        target_station_cache = self._build_target_station_cache(
            targets,
            base_stations,
            actions,
        )
        for receiver in range(station_count):
            observed_targets = torch.nonzero(
                candidates[:, receiver],
                as_tuple=False,
            ).reshape(-1)
            if len(observed_targets) == 0:
                continue
            self_paths = self._build_self_paths(
                targets,
                velocities,
                base_stations,
                actions,
                receiver,
                wavelength,
                target_station_cache,
            )
            cell_delay = self_paths["delay"][observed_targets]
            cell_doppler = self_paths["doppler"][observed_targets]
            direct_paths = self._build_direct_paths(
                base_stations,
                actions,
                receiver,
                wavelength,
            )
            bistatic_paths = self._build_bistatic_paths(
                targets,
                velocities,
                base_stations,
                actions,
                receiver,
                wavelength,
                target_station_cache,
            )
            path_groups = (self_paths, direct_paths, bistatic_paths)
            path_categories = torch.cat(
                [
                    torch.full(
                        (len(paths["amplitude"]),),
                        category,
                        dtype=torch.int64,
                        device=self.device,
                    )
                    for category, paths in enumerate(path_groups)
                ]
            )
            clean_sums, total_leakage = self._sum_paths_to_cells(
                amplitude=torch.cat(
                    [paths["amplitude"] for paths in path_groups]
                ),
                delay=torch.cat([paths["delay"] for paths in path_groups]),
                doppler=torch.cat(
                    [paths["doppler"] for paths in path_groups]
                ),
                tx_stations=torch.cat(
                    [paths["tx_station"] for paths in path_groups]
                ),
                path_categories=path_categories,
                category_count=3,
                receiver=receiver,
                cell_delay=cell_delay,
                cell_doppler=cell_doppler,
                pair_kernel=pair_kernel,
                station_count=station_count,
            )
            pair_index = receiver * station_count + receiver
            desired_delay = torch.zeros(
                len(observed_targets), dtype=torch.float32, device=self.device
            )
            desired_category = torch.zeros(
                len(observed_targets), dtype=torch.int64, device=self.device
            )
            desired_amplitude = (
                self_paths["amplitude"][observed_targets]
                * pair_kernel.coherent_gain[pair_index]
                * (
                    torch.ones_like(desired_delay, dtype=torch.complex64)
                    + self._diffuse_response(
                        desired_delay,
                        desired_delay,
                        desired_category,
                    )
                )
            )
            signal_power[observed_targets, receiver] = torch.abs(
                desired_amplitude
            ) ** 2
            self_interference[observed_targets, receiver] = torch.abs(
                clean_sums[0] - desired_amplitude
            ) ** 2
            direct_interference[observed_targets, receiver] = torch.abs(
                clean_sums[1]
            ) ** 2
            bistatic_interference[observed_targets, receiver] = torch.abs(
                clean_sums[2]
            ) ** 2
            phase_noise_interference[observed_targets, receiver] = torch.abs(
                total_leakage
            ) ** 2
            thermal_noise[observed_targets, receiver] = (
                self._receiver_noise_power(receiver, actions[receiver])
            )

        total_interference = (
            self_interference
            + direct_interference
            + bistatic_interference
            + phase_noise_interference
        )
        denominator = total_interference + thermal_noise
        sinr = signal_power / torch.clamp(
            denominator,
            min=torch.finfo(torch.float32).tiny,
        )
        iot_ratio = total_interference / torch.clamp(
            thermal_noise,
            min=torch.finfo(torch.float32).tiny,
        )
        iot_db = torch.maximum(
            10.0
            * torch.log10(
                torch.clamp(
                    iot_ratio,
                    min=10.0 ** (self.parameters.iot_floor_db / 10.0),
                )
            ),
            torch.full_like(iot_ratio, self.parameters.iot_floor_db),
        )
        return RangeDopplerInterferenceResult(
            signal_power_w=signal_power,
            self_interference_power_w=self_interference,
            direct_interference_power_w=direct_interference,
            bistatic_interference_power_w=bistatic_interference,
            phase_noise_interference_power_w=phase_noise_interference,
            thermal_noise_power_w=thermal_noise,
            sinr_linear=sinr,
            iot_db=iot_db,
        )

    def _build_self_paths(
        self,
        targets: torch.Tensor,
        velocities: torch.Tensor,
        base_stations: torch.Tensor,
        actions: torch.Tensor,
        receiver: int,
        wavelength: float,
        target_station_cache: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        ranges = target_station_cache["range"][receiver]
        unit_direction = target_station_cache["unit"][receiver]
        station_indices = torch.full(
            (len(targets),),
            receiver,
            dtype=torch.int64,
            device=self.device,
        )
        tx_gain = target_station_cache["tx_gain"][receiver]
        rx_gain = target_station_cache["rx_gain"][receiver]
        delay = 2.0 * ranges / self.config.speed_of_light_mps
        doppler = (
            2.0
            * torch.sum(velocities * unit_direction, dim=1)
            / wavelength
        )
        base_power = (
            self.parameters.self_path_extra_loss
            * self.parameters.transmit_power_w
            * self.parameters.radar_cross_section_m2
            * wavelength ** 2
            / ((4.0 * math.pi) ** 3 * ranges ** 4)
        )
        propagation_phase = torch.exp(
            -1j * 2.0 * math.pi * self.config.carrier_frequency_hz * delay
        )
        return {
            "amplitude": (
                torch.sqrt(base_power) * tx_gain * rx_gain * propagation_phase
            ),
            "delay": delay,
            "doppler": doppler,
            "tx_station": station_indices,
        }

    def _build_direct_paths(
        self,
        base_stations: torch.Tensor,
        actions: torch.Tensor,
        receiver: int,
        wavelength: float,
    ) -> dict[str, torch.Tensor]:
        station_count = len(base_stations)
        transmitters = torch.arange(
            station_count,
            dtype=torch.int64,
            device=self.device,
        )
        transmitters = transmitters[transmitters != receiver]
        if len(transmitters) == 0:
            return self._empty_paths()

        tx_displacement = (
            base_stations[receiver] - base_stations[transmitters]
        )
        rx_displacement = (
            base_stations[transmitters] - base_stations[receiver]
        )
        ranges = torch.linalg.vector_norm(
            tx_displacement,
            dim=1,
        ).clamp_min(1.0)
        tx_phi, tx_theta = self._local_angles(tx_displacement)
        rx_phi, rx_theta = self._local_angles(rx_displacement)
        tx_gain = self.pattern.selected_transmit_field_response(
            tx_phi,
            tx_theta,
            transmitters,
            actions[transmitters],
            self.hardware,
        )
        receiver_indices = torch.full_like(transmitters, receiver)
        receiver_actions = torch.full_like(transmitters, actions[receiver])
        rx_gain = self.pattern.selected_receive_field_response(
            rx_phi,
            rx_theta,
            receiver_indices,
            receiver_actions,
            self.hardware,
        )
        delay = ranges / self.config.speed_of_light_mps
        base_power = (
            self.parameters.direct_path_extra_loss
            * self.parameters.transmit_power_w
            * wavelength ** 2
            / ((4.0 * math.pi) ** 2 * ranges ** 2)
        )
        propagation_phase = torch.exp(
            -1j * 2.0 * math.pi * self.config.carrier_frequency_hz * delay
        )
        return {
            "amplitude": (
                torch.sqrt(base_power) * tx_gain * rx_gain * propagation_phase
            ),
            "delay": delay,
            "doppler": torch.zeros_like(delay),
            "tx_station": transmitters,
        }

    def _build_bistatic_paths(
        self,
        targets: torch.Tensor,
        velocities: torch.Tensor,
        base_stations: torch.Tensor,
        actions: torch.Tensor,
        receiver: int,
        wavelength: float,
        target_station_cache: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        station_count = len(base_stations)
        transmitters = torch.arange(
            station_count,
            dtype=torch.int64,
            device=self.device,
        )
        transmitters = transmitters[transmitters != receiver]
        if len(transmitters) == 0 or len(targets) == 0:
            return self._empty_paths()

        transmitter_grid = transmitters[:, None].expand(
            len(transmitters),
            len(targets),
        )
        target_grid = torch.arange(
            len(targets),
            dtype=torch.int64,
            device=self.device,
        )[None, :].expand_as(transmitter_grid)
        path_transmitters = transmitter_grid.reshape(-1)
        path_targets = target_grid.reshape(-1)
        tx_range = target_station_cache["range"][
            path_transmitters,
            path_targets,
        ]
        rx_range = target_station_cache["range"][receiver, path_targets]
        tx_unit = target_station_cache["unit"][
            path_transmitters,
            path_targets,
        ]
        rx_unit = target_station_cache["unit"][receiver, path_targets]
        tx_gain = target_station_cache["tx_gain"][
            path_transmitters,
            path_targets,
        ]
        rx_gain = target_station_cache["rx_gain"][receiver, path_targets]
        delay = (
            tx_range + rx_range
        ) / self.config.speed_of_light_mps
        doppler = torch.sum(
            velocities[path_targets] * (tx_unit + rx_unit),
            dim=1,
        ) / wavelength
        base_power = (
            self.parameters.bistatic_path_extra_loss
            * self.parameters.transmit_power_w
            * self.parameters.radar_cross_section_m2
            * wavelength ** 2
            / (
                (4.0 * math.pi) ** 3
                * tx_range ** 2
                * rx_range ** 2
            )
        )
        propagation_phase = torch.exp(
            -1j * 2.0 * math.pi * self.config.carrier_frequency_hz * delay
        )
        return {
            "amplitude": (
                torch.sqrt(base_power) * tx_gain * rx_gain * propagation_phase
            ),
            "delay": delay,
            "doppler": doppler,
            "tx_station": path_transmitters,
        }

    def _build_target_station_cache(
        self,
        targets: torch.Tensor,
        base_stations: torch.Tensor,
        actions: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        station_count = len(base_stations)
        target_count = len(targets)
        station_grid = torch.arange(
            station_count,
            dtype=torch.int64,
            device=self.device,
        )[:, None].expand(station_count, target_count)
        target_grid = torch.arange(
            target_count,
            dtype=torch.int64,
            device=self.device,
        )[None, :].expand_as(station_grid)
        flat_stations = station_grid.reshape(-1)
        flat_targets = target_grid.reshape(-1)
        displacement = (
            targets[flat_targets] - base_stations[flat_stations]
        )
        ranges = torch.linalg.vector_norm(
            displacement,
            dim=1,
        ).clamp_min(1.0)
        unit_direction = displacement / ranges[:, None]
        phi, theta = self._local_angles(displacement)
        flat_actions = actions[flat_stations]
        tx_gain = self.pattern.selected_transmit_field_response(
            phi,
            theta,
            flat_stations,
            flat_actions,
            self.hardware,
        )
        rx_gain = self.pattern.selected_receive_field_response(
            phi,
            theta,
            flat_stations,
            flat_actions,
            self.hardware,
        )
        return {
            "range": ranges.reshape(station_count, target_count),
            "unit": unit_direction.reshape(
                station_count,
                target_count,
                3,
            ),
            "tx_gain": tx_gain.reshape(station_count, target_count),
            "rx_gain": rx_gain.reshape(station_count, target_count),
        }

    def _empty_paths(self) -> dict[str, torch.Tensor]:
        empty_real = torch.empty(
            0,
            dtype=torch.float32,
            device=self.device,
        )
        return {
            "amplitude": torch.empty(
                0,
                dtype=torch.complex64,
                device=self.device,
            ),
            "delay": empty_real,
            "doppler": empty_real,
            "tx_station": torch.empty(
                0,
                dtype=torch.int64,
                device=self.device,
            ),
        }

    def _sum_paths_to_cells(
        self,
        amplitude: torch.Tensor,
        delay: torch.Tensor,
        doppler: torch.Tensor,
        tx_stations: torch.Tensor,
        path_categories: torch.Tensor,
        category_count: int,
        receiver: int,
        cell_delay: torch.Tensor,
        cell_doppler: torch.Tensor,
        pair_kernel: WienerKernel,
        station_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        clean_sum = torch.zeros(
            (category_count, len(cell_delay)),
            dtype=torch.complex64,
            device=self.device,
        )
        leakage_sum = torch.zeros(
            len(cell_delay),
            dtype=torch.complex64,
            device=self.device,
        )
        # 站对核采用稀疏索引后无需复制整块频谱，可使用大路径批次降低 CUDA 启动开销。
        chunk_size = 16384
        for start in range(0, len(amplitude), chunk_size):
            stop = min(start + chunk_size, len(amplitude))
            delay_offset = (
                delay[start:stop, None] - cell_delay[None, :]
            )
            doppler_offset = (
                doppler[start:stop, None] - cell_doppler[None, :]
            )
            pair_indices = (
                tx_stations[start:stop] * station_count + receiver
            )
            clean_response = self.processor.clean_response(
                delay_offset,
                doppler_offset,
            )
            coherent_response = (
                pair_kernel.coherent_gain[pair_indices, None] * clean_response
            )
            if self._diffuse_profiles:
                coherent_response = coherent_response + (
                    pair_kernel.coherent_gain[pair_indices, None]
                    * self._diffuse_response(
                        delay_offset,
                        doppler_offset,
                        path_categories[start:stop],
                    )
                )
            full_response = self.processor.response_for_station_pairs(
                delay_offset,
                doppler_offset,
                pair_kernel,
                pair_indices,
            )
            path_amplitude = amplitude[start:stop, None]
            clean_sum.index_add_(
                0,
                path_categories[start:stop],
                path_amplitude * coherent_response,
            )
            leakage_sum += torch.sum(
                path_amplitude * (full_response - coherent_response),
                dim=0,
            )
        return clean_sum, leakage_sum

    def _receiver_noise_power(
        self,
        receiver: int,
        action: torch.Tensor,
    ) -> torch.Tensor:
        weight = self.pattern.codebook.weights[action]
        channel_weight = self.hardware.rx_channel[receiver] * weight
        noise_gain = torch.sum(torch.abs(channel_weight) ** 2)
        return self.parameters.noise_power_w * noise_gain

    def _local_angles(
        self,
        displacement: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        horizontal_range = torch.linalg.vector_norm(
            displacement[:, :2],
            dim=1,
        )
        absolute_azimuth = torch.atan2(
            displacement[:, 1],
            displacement[:, 0],
        )
        sector_boresight = math.radians(
            self.config.working_sector_boresight_deg
        )
        local_azimuth = torch.remainder(
            absolute_azimuth - sector_boresight + math.pi,
            2.0 * math.pi,
        ) - math.pi
        elevation = torch.atan2(
            displacement[:, 2],
            horizontal_range.clamp_min(1e-9),
        )
        phi = torch.remainder(
            90.0 + torch.rad2deg(local_azimuth),
            360.0,
        )
        theta = 90.0 + torch.rad2deg(elevation)
        return phi, theta


class ProbabilityDetector:
    """用非中心卡方模型把测得 SINR 映射为检测概率。"""

    def __init__(
        self,
        false_alarm_probability: float,
        device: str | torch.device = "cpu",
    ):
        if not 0.0 < false_alarm_probability < 1.0:
            raise ValueError("虚警概率必须位于 (0, 1) 内")
        self.false_alarm_probability = float(false_alarm_probability)
        self.device = torch.device(device)
        self.threshold = -2.0 * math.log(self.false_alarm_probability)

    def detection_probability(
        self,
        sinr_linear: torch.Tensor,
    ) -> torch.Tensor:
        """计算自由度为 2、非中心参数为 2·SINR 的检测概率。"""
        sinr = torch.as_tensor(
            sinr_linear,
            dtype=torch.float64,
            device=self.device,
        )
        if torch.any(sinr < 0.0):
            raise ValueError("线性 SINR 不能为负数")

        original_shape = sinr.shape
        gamma = sinr.reshape(-1)
        # 泊松混合展开避免依赖 CPU 专用的 scipy.stats，并可直接批量运行在 CUDA。
        orders = torch.arange(
            512,
            dtype=torch.float64,
            device=self.device,
        )
        safe_gamma = torch.clamp(gamma, min=torch.finfo(torch.float64).tiny)
        log_weights = (
            -gamma[:, None]
            + orders[None, :] * torch.log(safe_gamma[:, None])
            - torch.lgamma(orders[None, :] + 1.0)
        )
        central_survival = torch.special.gammaincc(
            orders + 1.0,
            torch.full_like(orders, self.threshold / 2.0),
        )
        probability = torch.sum(
            torch.exp(log_weights) * central_survival[None, :],
            dim=1,
        )
        # 此门限下 SINR≥200 时漏检概率已远低于 float32 分辨率，同时避免截断级数失真。
        probability = torch.where(
            gamma >= 200.0,
            torch.ones_like(probability),
            probability,
        )
        return torch.clamp(
            probability,
            min=self.false_alarm_probability,
            max=1.0,
        ).to(dtype=torch.float32).reshape(original_shape)

    def sample(
        self,
        sinr_linear: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """按检测概率采样布尔检测结果。"""
        probability = self.detection_probability(sinr_linear)
        random_draw = torch.rand(
            probability.shape,
            dtype=probability.dtype,
            device=self.device,
            generator=generator,
        )
        return random_draw < probability


class BlindSearchPhysicalFeedback:
    """把内部物理真值转换为 Actor 可用的有限扫描测量摘要。"""

    def __init__(
        self,
        config: BlindSearchConfig,
        pattern_path: str | Path,
        parameters: RangeDopplerLinkParameters,
        device: str | torch.device = "cpu",
    ):
        self.config = config
        self.pattern_path = Path(pattern_path)
        self.parameters = parameters
        self.device = torch.device(device)
        self.detector = ProbabilityDetector(
            config.false_alarm_probability,
            device=self.device,
        )
        self._model: RangeDopplerInterferenceModel | None = None
        self._wiener_process: WienerPhaseNoise | None = None
        self._detection_generator: torch.Generator | None = None
        self._cycle_index = -1
        self._detected_target_ids: set[int] = set()
        self._last_evaluation_record: PrivilegedScanEvaluation | None = None

    def reset_scene(self, seed: int) -> None:
        """按环境硬件样本标识重建场景级误差和连续相位过程。"""
        seed = int(seed)
        hardware = SceneHardwareImpairments.sample(
            self.config,
            seed=seed,
            device=self.device,
        )
        self._model = RangeDopplerInterferenceModel(
            config=self.config,
            pattern_path=self.pattern_path,
            parameters=self.parameters,
            hardware=hardware,
            device=self.device,
        )
        self._wiener_process = WienerPhaseNoise(
            self.config,
            fast_time_samples=self.parameters.range_doppler.fast_time_samples,
            seed=seed ^ 0x5A17,
            device=self.device,
        )
        self._detection_generator = torch.Generator(
            device=self.device
        ).manual_seed(seed ^ 0xD37E)
        self._cycle_index = -1
        self._detected_target_ids.clear()
        self._last_evaluation_record = None

    def measure(
        self,
        target_ids: np.ndarray,
        target_positions_m: np.ndarray,
        target_velocities_mps: np.ndarray,
        base_station_positions_m: np.ndarray,
        responsible_base_stations: np.ndarray,
        actions: np.ndarray,
        cycle_index: int,
    ) -> ScanFeedback:
        """生成检测采样、已检测 SINR 摘要和各接收站 IoT。"""
        if (
            self._model is None
            or self._wiener_process is None
            or self._detection_generator is None
        ):
            raise RuntimeError("物理反馈模型必须先调用 reset_scene()")
        if cycle_index != self._cycle_index:
            self._cycle_index = int(cycle_index)
            self._detected_target_ids.clear()

        station_count = len(base_station_positions_m)
        detection_count = np.zeros(station_count, dtype=np.float32)
        new_count = np.zeros(station_count, dtype=np.float32)
        mean_sinr_db = np.zeros(station_count, dtype=np.float32)
        max_sinr_db = np.zeros(station_count, dtype=np.float32)
        iot_db = np.zeros(station_count, dtype=np.float32)
        wiener_slot = self._wiener_process.advance_slot()

        responsible_array = np.asarray(
            responsible_base_stations,
            dtype=np.int64,
        )
        valid = responsible_array >= 0
        if not np.any(valid):
            self._last_evaluation_record = PrivilegedScanEvaluation(
                target_ids=np.empty(0, dtype=np.int64),
                responsible_base_stations=np.empty(0, dtype=np.int64),
                sinr_db=np.empty(0, dtype=np.float32),
                detected=np.empty(0, dtype=bool),
                iot_db=np.empty(0, dtype=np.float32),
            )
            return ScanFeedback(
                new_detection_count=new_count,
                mean_measured_sinr_db=mean_sinr_db,
                max_measured_sinr_db=max_sinr_db,
                iot_db=iot_db,
                detection_count=detection_count,
            )

        valid_ids = np.asarray(target_ids, dtype=np.int64)[valid]
        valid_responsible = responsible_array[valid]
        result = self._model.evaluate(
            target_positions_m=np.asarray(target_positions_m)[valid],
            target_velocities_mps=np.asarray(target_velocities_mps)[valid],
            base_station_positions_m=base_station_positions_m,
            responsible_base_stations=valid_responsible,
            actions=actions,
            wiener_slot=wiener_slot,
        )
        detections = self.detector.sample(
            result.sinr_linear,
            generator=self._detection_generator,
        ).detach().cpu().numpy()
        sinr_db = (
            10.0
            * torch.log10(
                torch.clamp(result.sinr_linear, min=1e-20)
            )
        ).detach().cpu().numpy()
        result_iot_db = result.iot_db.detach().cpu().numpy()
        self._last_evaluation_record = PrivilegedScanEvaluation(
            target_ids=valid_ids.copy(),
            responsible_base_stations=valid_responsible.copy(),
            sinr_db=sinr_db.astype(np.float32, copy=True),
            detected=detections.astype(bool, copy=True),
            iot_db=result_iot_db.astype(np.float32, copy=True),
        )

        for station in range(station_count):
            assigned = valid_responsible == station
            if np.any(assigned):
                iot_db[station] = float(np.mean(result_iot_db[assigned]))
            detected = assigned & detections
            detection_count[station] = float(np.count_nonzero(detected))
            if not np.any(detected):
                continue
            detected_ids = valid_ids[detected]
            new_ids = [
                int(target_id)
                for target_id in detected_ids
                if int(target_id) not in self._detected_target_ids
            ]
            new_count[station] = float(len(new_ids))
            mean_sinr_db[station] = float(np.mean(sinr_db[detected]))
            max_sinr_db[station] = float(np.max(sinr_db[detected]))
            self._detected_target_ids.update(
                int(target_id) for target_id in detected_ids
            )

        return ScanFeedback(
            new_detection_count=new_count,
            mean_measured_sinr_db=mean_sinr_db,
            max_measured_sinr_db=max_sinr_db,
            iot_db=iot_db,
            detection_count=detection_count,
        )

    def privileged_evaluation_record(self) -> PrivilegedScanEvaluation:
        """返回最近时隙目标级真值；该接口只允许离线评价调用。"""
        if self._last_evaluation_record is None:
            raise RuntimeError("尚未生成目标级评价记录")
        return self._last_evaluation_record.copy()


class MeasuredElementPattern:
    """加载实测单阵元方向图，并在 Torch 设备上执行双线性插值。"""

    def __init__(
        self,
        pattern_path: str | Path,
        device: str | torch.device = "cpu",
    ):
        self.device = torch.device(device)
        gain_db, azimuth_deg, elevation_deg = self._load_pattern(
            Path(pattern_path)
        )
        expected_shape = (len(elevation_deg), len(azimuth_deg))
        if gain_db.shape != expected_shape:
            raise ValueError("单阵元方向图尺寸与角度轴不匹配")

        periodic_gain_db = torch.as_tensor(
            gain_db,
            dtype=torch.float32,
            device=self.device,
        )
        self.gain_db_grid = torch.cat(
            (periodic_gain_db, periodic_gain_db[:, :1]),
            dim=1,
        )
        self.azimuth_axis_deg = torch.as_tensor(
            [*azimuth_deg, 360.0],
            dtype=torch.float32,
            device=self.device,
        )
        self.elevation_axis_deg = torch.as_tensor(
            elevation_deg.copy(),
            dtype=torch.float32,
            device=self.device,
        )

    @staticmethod
    def _load_pattern(
        pattern_path: Path,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """读取 MATLAB 中间文件或版本库内的原始 Excel 数据。"""
        if pattern_path.suffix.lower() == ".mat":
            data = loadmat(pattern_path)
            return (
                data["element_gain_dB"],
                data["az_deg"].reshape(-1),
                data["el_deg"].reshape(-1),
            )
        if pattern_path.suffix.lower() != ".xlsx":
            raise ValueError("单阵元方向图仅支持 .mat 或 .xlsx 文件")

        workbook = load_workbook(
            pattern_path,
            read_only=True,
            data_only=True,
        )
        try:
            sheet = workbook["Sheet1"]
            gain = np.asarray(
                list(
                    sheet.iter_rows(
                        min_row=2,
                        max_row=141,
                        min_col=2,
                        max_col=142,
                        values_only=True,
                    )
                ),
                dtype=np.float64,
            )
            count = np.asarray(
                list(
                    sheet.iter_rows(
                        min_row=145,
                        max_row=284,
                        min_col=2,
                        max_col=142,
                        values_only=True,
                    )
                ),
                dtype=np.float64,
            )
        finally:
            workbook.close()

        # 与 savebeam.m 完全一致：列优先拉平，仅删除末尾补零，再按计数展开。
        gain_vector = gain.reshape(-1, order="F")
        count_vector = count.reshape(-1, order="F")
        gain_last = np.flatnonzero(gain_vector != 0.0)[-1] + 1
        count_last = np.flatnonzero(count_vector != 0.0)[-1] + 1
        if gain_last != count_last:
            raise ValueError("Excel 增益与重复计数的有效长度不一致")
        repeated = np.repeat(
            gain_vector[:gain_last],
            count_vector[:count_last].astype(np.int64),
        )
        if repeated.size != 360 * 181:
            raise ValueError("Excel 方向图展开后必须包含 360×181 个采样点")
        gain_db = repeated.reshape((360, 181), order="F").T
        return gain_db, np.arange(360), np.arange(181)

    def gain_db(
        self,
        azimuth_deg: torch.Tensor,
        elevation_deg: torch.Tensor,
    ) -> torch.Tensor:
        """查询方向图功率增益 dB；方位周期延拓，俯仰限制到数据范围。"""
        azimuth, elevation = torch.broadcast_tensors(
            torch.as_tensor(
                azimuth_deg,
                dtype=torch.float32,
                device=self.device,
            ),
            torch.as_tensor(
                elevation_deg,
                dtype=torch.float32,
                device=self.device,
            ),
        )
        original_shape = azimuth.shape
        azimuth = torch.remainder(azimuth.reshape(-1), 360.0)
        elevation = torch.clamp(
            elevation.reshape(-1),
            float(self.elevation_axis_deg[0]),
            float(self.elevation_axis_deg[-1]),
        )

        azimuth_high = torch.searchsorted(
            self.azimuth_axis_deg,
            azimuth,
            right=True,
        ).clamp(1, len(self.azimuth_axis_deg) - 1)
        elevation_high = torch.searchsorted(
            self.elevation_axis_deg,
            elevation,
            right=True,
        ).clamp(1, len(self.elevation_axis_deg) - 1)
        azimuth_low = azimuth_high - 1
        elevation_low = elevation_high - 1

        azimuth_fraction = (
            azimuth - self.azimuth_axis_deg[azimuth_low]
        ) / (
            self.azimuth_axis_deg[azimuth_high]
            - self.azimuth_axis_deg[azimuth_low]
        )
        elevation_fraction = (
            elevation - self.elevation_axis_deg[elevation_low]
        ) / (
            self.elevation_axis_deg[elevation_high]
            - self.elevation_axis_deg[elevation_low]
        )

        lower_left = self.gain_db_grid[elevation_low, azimuth_low]
        lower_right = self.gain_db_grid[elevation_low, azimuth_high]
        upper_left = self.gain_db_grid[elevation_high, azimuth_low]
        upper_right = self.gain_db_grid[elevation_high, azimuth_high]
        lower = lower_left + azimuth_fraction * (lower_right - lower_left)
        upper = upper_left + azimuth_fraction * (upper_right - upper_left)
        interpolated = lower + elevation_fraction * (upper - lower)
        return interpolated.reshape(original_shape)

    def field_gain(
        self,
        azimuth_deg: torch.Tensor,
        elevation_deg: torch.Tensor,
    ) -> torch.Tensor:
        """把功率增益 dB 转换为线性场幅度。"""
        return torch.pow(
            10.0,
            self.gain_db(azimuth_deg, elevation_deg) / 20.0,
        )


class DFTBeamCodebook:
    """按 MATLAB 参考实现构造 32H×16V 级联 DFT 工作码本。"""

    def __init__(
        self,
        config: BlindSearchConfig,
        device: str | torch.device = "cpu",
    ):
        if (config.array_horizontal, config.array_vertical) != (32, 16):
            raise ValueError("筛选后的 DFT 码本要求 32H×16V 阵列")
        self.config = config
        self.device = torch.device(device)
        self.original_indices = torch.as_tensor(
            config.filtered_dft_indices,
            dtype=torch.int64,
            device=self.device,
        )
        self.dft_indices = self._decode_dft_indices()
        self.weights = self._build_weights()

    def _decode_dft_indices(self) -> torch.Tensor:
        k = self.original_indices
        p = torch.div(k, 32, rounding_mode="floor")
        q = torch.div(k.remainder(32), 4, rounding_mode="floor")
        mh = torch.div(k.remainder(4), 2, rounding_mode="floor")
        mv = k.remainder(2)
        return torch.stack((p, q, mh, mv), dim=1)

    def _build_weights(self) -> torch.Tensor:
        p, q, mh, mv = self.dft_indices.unbind(dim=1)
        horizontal_subarray_index = torch.arange(
            16,
            dtype=torch.float32,
            device=self.device,
        )
        vertical_subarray_index = torch.arange(
            8,
            dtype=torch.float32,
            device=self.device,
        )
        horizontal_subarray = torch.exp(
            -1j
            * 2.0
            * math.pi
            * p[:, None]
            * horizontal_subarray_index[None, :]
            / 16.0
        )
        vertical_subarray = torch.exp(
            -1j
            * 2.0
            * math.pi
            * q[:, None]
            * vertical_subarray_index[None, :]
            / 8.0
        )
        horizontal_sign = (1 - 2 * mh).to(torch.float32)[:, None]
        vertical_sign = (1 - 2 * mv).to(torch.float32)[:, None]
        horizontal = torch.cat(
            (
                horizontal_subarray,
                horizontal_sign * horizontal_subarray,
            ),
            dim=1,
        )
        vertical = torch.cat(
            (
                vertical_subarray,
                vertical_sign * vertical_subarray,
            ),
            dim=1,
        )
        matlab_kron_order = torch.einsum(
            "bh,bv->bhv",
            horizontal,
            vertical,
        ).reshape(len(self.original_indices), -1)
        return torch.conj(matlab_kron_order) / math.sqrt(
            self.config.array_horizontal * self.config.array_vertical
        )

    def steering_vectors(
        self,
        phi_deg: torch.Tensor,
        theta_deg: torch.Tensor,
    ) -> torch.Tensor:
        """按 MATLAB 的球坐标约定生成每个查询方向的阵列导向矢量。"""
        phi, theta = torch.broadcast_tensors(
            torch.as_tensor(
                phi_deg,
                dtype=torch.float32,
                device=self.device,
            ),
            torch.as_tensor(
                theta_deg,
                dtype=torch.float32,
                device=self.device,
            ),
        )
        phi = torch.deg2rad(phi.reshape(-1))
        theta = torch.deg2rad(theta.reshape(-1))
        horizontal_direction_cosine = (
            torch.sin(theta) * torch.sin(phi - math.pi / 2.0)
        )
        vertical_direction_cosine = -torch.cos(theta)

        horizontal_positions = (
            torch.arange(
                self.config.array_horizontal,
                dtype=torch.float32,
                device=self.device,
            )
            * self.config.element_spacing_wavelength
        ).repeat_interleave(self.config.array_vertical)
        vertical_positions = (
            torch.arange(
                self.config.array_vertical,
                dtype=torch.float32,
                device=self.device,
            )
            * self.config.element_spacing_wavelength
        ).repeat(self.config.array_horizontal)
        phase = 2.0 * math.pi * (
            horizontal_direction_cosine[:, None]
            * horizontal_positions[None, :]
            + vertical_direction_cosine[:, None]
            * vertical_positions[None, :]
        )
        return torch.exp(1j * phase)

    def array_field_response(
        self,
        phi_deg: torch.Tensor,
        theta_deg: torch.Tensor,
    ) -> torch.Tensor:
        """返回所有查询方向对 149 个波束的复数阵列场响应。"""
        steering = self.steering_vectors(phi_deg, theta_deg)
        return steering @ torch.conj(self.weights).transpose(0, 1)


class PhysicalBeamPattern:
    """组合实测单阵元方向图和 32H×16V DFT 阵列响应。"""

    def __init__(
        self,
        config: BlindSearchConfig,
        pattern_path: str | Path,
        device: str | torch.device = "cpu",
        peak_power_gain_db: float | None = None,
    ):
        self.device = torch.device(device)
        self.codebook = DFTBeamCodebook(config, device=self.device)
        self.element_pattern = MeasuredElementPattern(
            pattern_path,
            device=self.device,
        )
        if peak_power_gain_db is not None and not math.isfinite(
            peak_power_gain_db
        ):
            raise ValueError("阵列峰值功率增益必须是有限值")
        native_peak_power_gain_db = float(
            torch.max(self.element_pattern.gain_db_grid).item()
        ) + 10.0 * math.log10(
            config.array_horizontal * config.array_vertical
        )
        self.peak_power_gain_db = peak_power_gain_db
        self._transmit_field_normalization = (
            1.0
            if peak_power_gain_db is None
            else 10.0
            ** ((peak_power_gain_db - native_peak_power_gain_db) / 20.0)
        )

    def field_response(
        self,
        phi_deg: torch.Tensor,
        theta_deg: torch.Tensor,
    ) -> torch.Tensor:
        """返回用于EIRP计算的发射单元-阵列复合场响应。"""
        array_response = self.codebook.array_field_response(
            phi_deg,
            theta_deg,
        )
        element_field = self.element_pattern.field_gain(
            phi_deg,
            theta_deg,
        ).reshape(-1, 1)
        return (
            self._transmit_field_normalization
            * element_field
            * array_response
        )

    def transmit_field_response(
        self,
        phi_deg: torch.Tensor,
        theta_deg: torch.Tensor,
        station_indices: torch.Tensor,
        hardware: SceneHardwareImpairments,
    ) -> torch.Tensor:
        """返回含场景级硬件误差的逐路径发射复场响应。"""
        steering = self.codebook.steering_vectors(phi_deg, theta_deg)
        stations = self._validate_station_indices(
            station_indices,
            expected_count=len(steering),
            station_count=len(hardware.tx_element),
        )
        array_response = (
            torch.conj(steering) * hardware.tx_array[stations]
        ) @ self.codebook.weights.transpose(0, 1)
        return self._apply_element_pattern(
            phi_deg,
            theta_deg,
            array_response,
            field_normalization=self._transmit_field_normalization,
        )

    def receive_field_response(
        self,
        phi_deg: torch.Tensor,
        theta_deg: torch.Tensor,
        station_indices: torch.Tensor,
        hardware: SceneHardwareImpairments,
    ) -> torch.Tensor:
        """返回含场景级硬件误差的逐路径接收复场响应。"""
        steering = self.codebook.steering_vectors(phi_deg, theta_deg)
        stations = self._validate_station_indices(
            station_indices,
            expected_count=len(steering),
            station_count=len(hardware.rx_element),
        )
        array_response = (
            steering * hardware.rx_array[stations]
        ) @ torch.conj(self.codebook.weights).transpose(0, 1)
        return self._apply_element_pattern(phi_deg, theta_deg, array_response)

    def selected_transmit_field_response(
        self,
        phi_deg: torch.Tensor,
        theta_deg: torch.Tensor,
        station_indices: torch.Tensor,
        action_indices: torch.Tensor,
        hardware: SceneHardwareImpairments,
    ) -> torch.Tensor:
        """仅计算每条路径所属发射站当前动作对应的复场响应。"""
        steering = self.codebook.steering_vectors(phi_deg, theta_deg)
        stations = self._validate_station_indices(
            station_indices,
            expected_count=len(steering),
            station_count=len(hardware.tx_element),
        )
        actions = self._validate_action_indices(action_indices, len(steering))
        selected_weights = self.codebook.weights[actions]
        array_response = torch.sum(
            torch.conj(steering)
            * hardware.tx_array[stations]
            * selected_weights,
            dim=1,
        )
        return self._apply_selected_element_pattern(
            phi_deg,
            theta_deg,
            array_response,
            field_normalization=self._transmit_field_normalization,
        )

    def selected_receive_field_response(
        self,
        phi_deg: torch.Tensor,
        theta_deg: torch.Tensor,
        station_indices: torch.Tensor,
        action_indices: torch.Tensor,
        hardware: SceneHardwareImpairments,
    ) -> torch.Tensor:
        """仅计算每条路径所属接收站当前动作对应的复场响应。"""
        steering = self.codebook.steering_vectors(phi_deg, theta_deg)
        stations = self._validate_station_indices(
            station_indices,
            expected_count=len(steering),
            station_count=len(hardware.rx_element),
        )
        actions = self._validate_action_indices(action_indices, len(steering))
        selected_weights = self.codebook.weights[actions]
        array_response = torch.sum(
            steering
            * hardware.rx_array[stations]
            * torch.conj(selected_weights),
            dim=1,
        )
        return self._apply_selected_element_pattern(
            phi_deg,
            theta_deg,
            array_response,
        )

    def _validate_station_indices(
        self,
        station_indices: torch.Tensor,
        expected_count: int,
        station_count: int,
    ) -> torch.Tensor:
        stations = torch.as_tensor(
            station_indices,
            dtype=torch.int64,
            device=self.device,
        ).reshape(-1)
        if len(stations) != expected_count:
            raise ValueError("基站索引数量必须与查询方向数量一致")
        if torch.any((stations < 0) | (stations >= station_count)):
            raise ValueError("硬件响应查询包含无效基站索引")
        return stations

    def _apply_element_pattern(
        self,
        phi_deg: torch.Tensor,
        theta_deg: torch.Tensor,
        array_response: torch.Tensor,
        field_normalization: float = 1.0,
    ) -> torch.Tensor:
        element_field = self.element_pattern.field_gain(
            phi_deg,
            theta_deg,
        ).reshape(-1, 1)
        return field_normalization * element_field * array_response

    def _validate_action_indices(
        self,
        action_indices: torch.Tensor,
        expected_count: int,
    ) -> torch.Tensor:
        actions = torch.as_tensor(
            action_indices,
            dtype=torch.int64,
            device=self.device,
        ).reshape(-1)
        if len(actions) != expected_count:
            raise ValueError("动作索引数量必须与查询方向数量一致")
        if torch.any((actions < 0) | (actions >= len(self.codebook.weights))):
            raise ValueError("方向图查询包含无效动作索引")
        return actions

    def _apply_selected_element_pattern(
        self,
        phi_deg: torch.Tensor,
        theta_deg: torch.Tensor,
        array_response: torch.Tensor,
        field_normalization: float = 1.0,
    ) -> torch.Tensor:
        element_field = self.element_pattern.field_gain(
            phi_deg,
            theta_deg,
        ).reshape(-1)
        return field_normalization * element_field * array_response

    def power_gain(
        self,
        phi_deg: torch.Tensor,
        theta_deg: torch.Tensor,
    ) -> torch.Tensor:
        """返回所有方向和波束的绝对复合功率增益。"""
        return torch.abs(self.field_response(phi_deg, theta_deg)) ** 2


@dataclass(frozen=True)
class RangeOnlyParameters:
    """尚未确认、必须由调用方显式提供的 range-only 链路参数。"""

    transmit_power_w: float
    radar_cross_section_m2: float
    noise_power_w: float


@dataclass(frozen=True)
class RangeOnlyResult:
    """最小单基地 range-only 物理切片的批量输出。"""

    ranges_m: torch.Tensor
    phi_deg: torch.Tensor
    theta_deg: torch.Tensor
    selected_field_response: torch.Tensor
    selected_tx_field_response: torch.Tensor
    selected_rx_field_response: torch.Tensor
    signal_power_w: torch.Tensor
    sinr_linear: torch.Tensor


class MonostaticRangeOnlyModel:
    """仅包含负责基站单基地回波和热噪声的最小物理模型。"""

    def __init__(
        self,
        config: BlindSearchConfig,
        pattern_path: str | Path,
        parameters: RangeOnlyParameters,
        device: str | torch.device = "cpu",
        hardware: SceneHardwareImpairments | None = None,
    ):
        if min(
            parameters.transmit_power_w,
            parameters.radar_cross_section_m2,
            parameters.noise_power_w,
        ) <= 0.0:
            raise ValueError("发射功率、RCS 和噪声功率必须为正数")
        self.config = config
        self.parameters = parameters
        self.device = torch.device(device)
        self.hardware = hardware
        self.pattern = PhysicalBeamPattern(
            config,
            pattern_path=pattern_path,
            device=self.device,
        )

    def evaluate(
        self,
        target_positions_m: torch.Tensor,
        base_station_positions_m: torch.Tensor,
        responsible_base_stations: torch.Tensor,
        actions: torch.Tensor,
    ) -> RangeOnlyResult:
        """批量计算每个目标在其唯一负责基站当前波束下的自回波。"""
        targets = torch.as_tensor(
            target_positions_m,
            dtype=torch.float32,
            device=self.device,
        )
        base_stations = torch.as_tensor(
            base_station_positions_m,
            dtype=torch.float32,
            device=self.device,
        )
        responsible = torch.as_tensor(
            responsible_base_stations,
            dtype=torch.int64,
            device=self.device,
        )
        actions = torch.as_tensor(
            actions,
            dtype=torch.int64,
            device=self.device,
        )
        if targets.ndim != 2 or targets.shape[1] != 3:
            raise ValueError("目标位置必须具有形状 (目标数, 3)")
        if responsible.shape != (len(targets),):
            raise ValueError("负责基站索引必须与目标数量一致")
        if torch.any((responsible < 0) | (responsible >= len(base_stations))):
            raise ValueError("每个目标都必须具有有效的唯一负责基站")
        if actions.shape != (len(base_stations),):
            raise ValueError("动作数量必须与输入基站数量一致")

        displacement = targets - base_stations[responsible]
        horizontal_range = torch.linalg.vector_norm(
            displacement[:, :2],
            dim=1,
        )
        ranges = torch.linalg.vector_norm(displacement, dim=1)
        absolute_azimuth = torch.atan2(
            displacement[:, 1],
            displacement[:, 0],
        )
        sector_boresight = math.radians(
            self.config.working_sector_boresight_deg
        )
        local_azimuth = torch.remainder(
            absolute_azimuth - sector_boresight + math.pi,
            2.0 * math.pi,
        ) - math.pi
        elevation = torch.atan2(
            displacement[:, 2],
            torch.clamp(horizontal_range, min=1e-9),
        )
        phi_deg = torch.remainder(
            90.0 + torch.rad2deg(local_azimuth),
            360.0,
        )
        theta_deg = 90.0 + torch.rad2deg(elevation)

        if self.hardware is None:
            all_rx_responses = self.pattern.field_response(phi_deg, theta_deg)
            all_tx_responses = torch.conj(all_rx_responses)
        else:
            all_tx_responses = self.pattern.transmit_field_response(
                phi_deg,
                theta_deg,
                station_indices=responsible,
                hardware=self.hardware,
            )
            all_rx_responses = self.pattern.receive_field_response(
                phi_deg,
                theta_deg,
                station_indices=responsible,
                hardware=self.hardware,
            )
        selected_actions = actions[responsible]
        target_indices = torch.arange(len(targets), device=self.device)
        selected_tx_response = all_tx_responses[
            target_indices,
            selected_actions,
        ]
        selected_rx_response = all_rx_responses[
            target_indices,
            selected_actions,
        ]
        selected_response = selected_rx_response
        wavelength = (
            self.config.speed_of_light_mps
            / self.config.carrier_frequency_hz
        )
        radar_factor = (
            self.parameters.transmit_power_w
            * self.parameters.radar_cross_section_m2
            * wavelength ** 2
            / (4.0 * math.pi) ** 3
        )
        signal_power = (
            radar_factor
            * torch.abs(selected_tx_response * selected_rx_response) ** 2
            / torch.clamp(ranges, min=1e-6) ** 4
        )
        sinr = signal_power / self.parameters.noise_power_w
        return RangeOnlyResult(
            ranges_m=ranges,
            phi_deg=phi_deg,
            theta_deg=theta_deg,
            selected_field_response=selected_response,
            selected_tx_field_response=selected_tx_response,
            selected_rx_field_response=selected_rx_response,
            signal_power_w=signal_power,
            sinr_linear=sinr,
        )
