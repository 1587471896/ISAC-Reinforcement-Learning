"""无先验盲搜索物理实验参数配置的严格加载与派生。"""

from dataclasses import dataclass
import json
import math
from pathlib import Path

from blind_search_environment import BlindSearchConfig, BlindSearchEnvironment
from blind_search_physics import (
    BlindSearchPhysicalFeedback,
    DiffuseMultipathParameters,
    RangeDopplerLinkParameters,
    RangeDopplerParameters,
)


@dataclass(frozen=True)
class PhysicalExperimentProfile:
    """经过系统参数一致性校验的物理实验配置。"""

    profile_id: str
    status: str
    source: str
    effective_transmit_power_w: float
    transmit_array_peak_gain_db: float | None
    max_eirp_dbm: float | None
    receiver_noise_power_in_band_w: float
    link_parameters: RangeDopplerLinkParameters
    assumptions: dict[str, str]


def load_physical_profile(
    profile_path: str | Path,
    config: BlindSearchConfig,
) -> PhysicalExperimentProfile:
    """加载 JSON，并拒绝与当前环境核心系统参数不一致的配置。"""
    path = Path(profile_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        system = data["system"]
        transmit = data["transmit"]
        target = data["target"]
        waveform = data["waveform"]
        noise = data["noise"]
        path_loss = data["path_extra_loss"]
        assumptions = data["assumptions"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(f"无法加载物理参数配置 {path}: {error}") from error

    expected_system = {
        "carrier_frequency_hz": config.carrier_frequency_hz,
        "bandwidth_hz": config.bandwidth_hz,
        "array_horizontal": config.array_horizontal,
        "array_vertical": config.array_vertical,
        "coherent_pulses": config.coherent_pulses,
        "pulse_repetition_interval_s": (
            config.pulse_repetition_interval_s
        ),
    }
    mismatches = [
        f"{name}: 配置={system.get(name)!r}, 环境={expected!r}"
        for name, expected in expected_system.items()
        if system.get(name) != expected
    ]
    if mismatches:
        raise ValueError(
            "物理配置与盲搜索环境不一致：\n" + "\n".join(mismatches)
        )

    source_power_w = float(transmit["source_power_w"])
    chain_gain_db = float(transmit["chain_gain_db"])
    effective_transmit_power_w = (
        source_power_w * 10.0 ** (chain_gain_db / 10.0)
    )
    array_peak_gain_raw = transmit.get("array_peak_gain_db")
    max_eirp_raw = transmit.get("max_eirp_dbm")
    if (array_peak_gain_raw is None) != (max_eirp_raw is None):
        raise ValueError("发射阵列峰值增益和最大EIRP必须同时提供")
    transmit_array_peak_gain_db = (
        None if array_peak_gain_raw is None else float(array_peak_gain_raw)
    )
    max_eirp_dbm = None if max_eirp_raw is None else float(max_eirp_raw)
    if transmit_array_peak_gain_db is not None:
        derived_max_eirp_dbm = (
            10.0 * math.log10(effective_transmit_power_w * 1e3)
            + transmit_array_peak_gain_db
        )
        if not math.isclose(
            derived_max_eirp_dbm,
            max_eirp_dbm,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "最大EIRP与端口功率、链增益和发射阵列峰值增益不一致："
                f"派生={derived_max_eirp_dbm:.6f} dBm，配置={max_eirp_dbm:.6f} dBm"
            )
    chirp_duration_s = float(waveform["chirp_duration_s"])
    fast_time_samples = int(waveform["fast_time_samples"])
    psd_dbm_per_mhz = float(noise["psd_dbm_per_mhz"])
    noise_dbm_in_band = (
        psd_dbm_per_mhz
        + 10.0 * math.log10(config.bandwidth_hz / 1e6)
    )
    receiver_noise_power_in_band_w = 10.0 ** (
        (noise_dbm_in_band - 30.0) / 10.0
    )
    total_processing_gain = (
        config.bandwidth_hz
        * chirp_duration_s
        * config.coherent_pulses
    )
    noise_power_after_filter_w = (
        receiver_noise_power_in_band_w / total_processing_gain
    )

    link_parameters = RangeDopplerLinkParameters(
        transmit_power_w=effective_transmit_power_w,
        radar_cross_section_m2=float(
            target["radar_cross_section_m2"]
        ),
        noise_power_w=noise_power_after_filter_w,
        range_doppler=RangeDopplerParameters(
            chirp_duration_s=chirp_duration_s,
            fast_time_samples=fast_time_samples,
        ),
        self_path_extra_loss=float(path_loss["self"]),
        direct_path_extra_loss=float(path_loss["direct"]),
        bistatic_path_extra_loss=float(path_loss["bistatic"]),
        iot_floor_db=float(data["iot_floor_db"]),
        array_peak_gain_db=transmit_array_peak_gain_db,
        diffuse_multipath=_load_diffuse_multipath(data),
    )
    return PhysicalExperimentProfile(
        profile_id=str(data["profile_id"]),
        status=str(data["status"]),
        source=str(data["source"]),
        effective_transmit_power_w=effective_transmit_power_w,
        transmit_array_peak_gain_db=transmit_array_peak_gain_db,
        max_eirp_dbm=max_eirp_dbm,
        receiver_noise_power_in_band_w=receiver_noise_power_in_band_w,
        link_parameters=link_parameters,
        assumptions={str(key): str(value) for key, value in assumptions.items()},
    )


def _load_diffuse_multipath(
    data: dict[str, object],
) -> DiffuseMultipathParameters | None:
    """读取可选完整多径段；旧配置缺少该段时继续使用确定径模型。"""
    raw = data.get("diffuse_multipath")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("diffuse_multipath必须是JSON对象")
    if not bool(raw.get("enabled", False)):
        return None
    target = raw.get("target_return")
    direct = raw.get("direct_path")
    if not isinstance(target, dict) or not isinstance(direct, dict):
        raise ValueError("弥散多径必须同时提供target_return和direct_path")
    return DiffuseMultipathParameters(
        seed=int(raw.get("seed", 20260825)),
        tap_oversample=int(raw.get("tap_oversample", 4)),
        target_eta_db=float(target["eta_db"]),
        target_reference_eq_range_m=float(target["reference_eq_range_m"]),
        target_reference_power_db=float(target["reference_power_db"]),
        target_tail_halfspan_eq_range_m=float(
            target["tail_halfspan_eq_range_m"]
        ),
        direct_eta_db=float(direct["eta_db"]),
        direct_reference_eq_range_m=float(direct["reference_eq_range_m"]),
        direct_reference_power_db=float(direct["reference_power_db"]),
        direct_tail_halfspan_eq_range_m=float(
            direct["tail_halfspan_eq_range_m"]
        ),
    )


def build_physical_environment(
    config: BlindSearchConfig,
    profile_path: str | Path,
    pattern_path: str | Path,
    device: str,
) -> tuple[BlindSearchEnvironment, PhysicalExperimentProfile]:
    """由显式实验参数构造使用真实物理反馈的无先验盲扫环境。"""
    profile = load_physical_profile(profile_path, config)
    feedback = BlindSearchPhysicalFeedback(
        config=config,
        pattern_path=pattern_path,
        parameters=profile.link_parameters,
        device=device,
    )
    environment = BlindSearchEnvironment(
        config=config,
        feedback_provider=feedback,
    )
    return environment, profile
