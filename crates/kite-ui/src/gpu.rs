//! Low-power integrated GPU (`PowerPreference::LowPower`) selection and
//! damage-driven frame scheduling for `KitePDF`.

use std::future::Future;
use std::pin::pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use slint::wgpu_30::{wgpu, WGPUConfiguration, WGPUSettings};
use tracing::{info, warn};

use crate::UiError;

/// Summary of an enumerated WGPU graphics adapter on the host system.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdapterSummary {
    /// Human-readable adapter name reported by the graphics driver.
    pub name: String,
    /// Vendor identifier (typically PCI vendor ID).
    pub vendor: u32,
    /// Device identifier (typically PCI device ID).
    pub device_id: u32,
    /// Adapter classification (integrated, discrete, virtual, CPU, or other).
    pub device_type: wgpu::DeviceType,
    /// Active WGPU backend API (Vulkan, DX12, Metal, GL, etc.).
    pub backend: wgpu::Backend,
    /// `true` when the adapter is an integrated GPU or low-power device.
    pub is_integrated_or_low_power: bool,
}

/// Active Slint graphics backend selection outcome.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuBackendStatus {
    /// Selected Slint renderer identifier.
    pub renderer: &'static str,
    /// Preferred adapter summary discovered during probing, if any.
    pub selected_adapter: Option<AdapterSummary>,
    /// Power preference configured on WGPU initialization.
    pub power_preference: wgpu::PowerPreference,
    /// `true` if `KitePDF` fell back to Slint's default/software backend.
    pub is_software_fallback: bool,
}

/// Returns [`WGPUSettings`] explicitly pinned to [`wgpu::PowerPreference::LowPower`]
/// so hybrid-GPU laptops prefer the integrated GPU and leave discrete GPUs asleep.
pub fn low_power_wgpu_settings() -> WGPUSettings {
    let mut settings = WGPUSettings::default();
    settings.power_preference = wgpu::PowerPreference::LowPower;
    #[cfg(target_os = "windows")]
    {
        // Pin WGPU on Windows to DX12 so Vulkan/GL probing never wakes discrete GPUs.
        settings.backends = wgpu::Backends::DX12;
    }
    settings.device_label = Some(std::borrow::Cow::Borrowed("kitepdf-lowpower-igpu"));
    settings
}

/// Enumerates available WGPU adapters and classifies integrated/low-power devices.
pub fn probe_low_power_adapters() -> Vec<AdapterSummary> {
    let settings = low_power_wgpu_settings();
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: settings.backends,
        flags: settings.instance_flags,
        backend_options: settings.backend_options,
        memory_budget_thresholds: settings.instance_memory_budget_thresholds,
        display: None,
    });

    let Some(adapters) = poll_once(instance.enumerate_adapters(settings.backends)) else {
        return Vec::new();
    };

    let mut summaries: Vec<AdapterSummary> = adapters
        .into_iter()
        .map(|adapter| {
            let info = adapter.get_info();
            AdapterSummary {
                name: info.name,
                vendor: info.vendor,
                device_id: info.device,
                device_type: info.device_type,
                backend: info.backend,
                is_integrated_or_low_power: matches!(
                    info.device_type,
                    wgpu::DeviceType::IntegratedGpu
                ),
            }
        })
        .collect();

    // Order integrated GPUs ahead of discrete/CPU fallback adapters.
    summaries.sort_by_key(|a| match a.device_type {
        wgpu::DeviceType::IntegratedGpu => 0_u8,
        wgpu::DeviceType::DiscreteGpu => 1_u8,
        wgpu::DeviceType::VirtualGpu => 2_u8,
        wgpu::DeviceType::Cpu => 3_u8,
        wgpu::DeviceType::Other => 4_u8,
    });

    summaries
}

/// Configures Slint to use WGPU 30 with [`wgpu::PowerPreference::LowPower`], falling back
/// gracefully to Slint's default backend if WGPU surface creation is unavailable.
///
/// # Errors
/// Returns [`UiError::BackendSelection`] if both the WGPU `LowPower` backend and the
/// fallback Slint backend fail to initialize.
pub fn select_low_power_backend() -> Result<GpuBackendStatus, UiError> {
    let settings = low_power_wgpu_settings();
    let backends = settings.backends;
    let wgpu_config = WGPUConfiguration::Automatic(settings);
    match slint::BackendSelector::new()
        .require_wgpu_30(wgpu_config)
        .select()
    {
        Ok(()) => {
            info!(
                backends = ?backends,
                "selected WGPU LowPower backend (deferred adapter enumeration)"
            );
            Ok(GpuBackendStatus {
                renderer: "wgpu-30-femtovg",
                selected_adapter: None,
                power_preference: wgpu::PowerPreference::LowPower,
                is_software_fallback: false,
            })
        }
        Err(wgpu_err) => {
            warn!(
                error = %wgpu_err,
                "WGPU LowPower backend unavailable; falling back to default Slint backend"
            );
            slint::BackendSelector::new()
                .select()
                .map_err(|fallback_err| {
                    UiError::BackendSelection(format!(
                        "WGPU LowPower init failed ({wgpu_err}); fallback init failed ({fallback_err})"
                    ))
                })?;

            Ok(GpuBackendStatus {
                renderer: "slint-default-fallback",
                selected_adapter: None,
                power_preference: wgpu::PowerPreference::LowPower,
                is_software_fallback: true,
            })
        }
    }
}

/// Coalesced damage-driven event-loop wakeup scheduler.
///
/// Guarantees zero unconditional idle animation timers (`0 FPS` idle): UI updates
/// are scheduled via [`slint::invoke_from_event_loop`] strictly when damage is marked.
#[derive(Debug, Clone, Default)]
pub struct DamageScheduler {
    pending: Arc<AtomicBool>,
}

impl DamageScheduler {
    /// Creates an idle [`DamageScheduler`] with no pending repaint.
    pub fn new() -> Self {
        Self {
            pending: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Marks the viewport as damaged and schedules `on_damage` on the Slint event loop
    /// if no repaint is already queued.
    pub fn mark_damaged<F>(&self, on_damage: F) -> bool
    where
        F: FnOnce() + Send + 'static,
    {
        if self
            .pending
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return false;
        }

        let flag = Arc::clone(&self.pending);
        if slint::invoke_from_event_loop(move || {
            flag.store(false, Ordering::Release);
            on_damage();
        })
        .is_err()
        {
            self.pending.store(false, Ordering::Release);
            return false;
        }
        true
    }

    /// Returns `true` when a damage callback is currently queued.
    pub fn is_pending(&self) -> bool {
        self.pending.load(Ordering::Acquire)
    }

    /// Clears any pending damage flag.
    pub fn clear(&self) {
        self.pending.store(false, Ordering::Release);
    }
}

fn poll_once<F: Future>(future: F) -> Option<F::Output> {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let pinned = pin!(future);
    match pinned.poll(&mut cx) {
        Poll::Ready(output) => Some(output),
        Poll::Pending => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_power_settings_enforce_low_power_preference() {
        let settings = low_power_wgpu_settings();
        assert_eq!(
            settings.power_preference,
            wgpu::PowerPreference::LowPower,
            "KitePDF must explicitly prefer LowPower integrated GPUs"
        );
        #[cfg(target_os = "windows")]
        assert_eq!(
            settings.backends,
            wgpu::Backends::DX12,
            "KitePDF on Windows must pin WGPU backends to DX12"
        );
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn low_power_settings_pin_dx12_on_windows() {
        let settings = low_power_wgpu_settings();
        assert_eq!(
            settings.backends,
            wgpu::Backends::DX12,
            "Windows LowPower settings must use DX12 exclusively"
        );
        assert_eq!(
            settings.power_preference,
            wgpu::PowerPreference::LowPower,
            "Windows LowPower settings must enforce LowPower preference"
        );
    }

    #[test]
    fn damage_scheduler_starts_idle_and_resets_cleanly() {
        let scheduler = DamageScheduler::new();
        assert!(
            !scheduler.is_pending(),
            "damage scheduler must be idle at initialization"
        );
        scheduler.clear();
        assert!(!scheduler.is_pending(), "clear keeps scheduler idle");
    }

    #[test]
    fn probe_adapters_runs_without_panicking() {
        let adapters = probe_low_power_adapters();
        for adapter in &adapters {
            assert_eq!(
                adapter.is_integrated_or_low_power,
                matches!(adapter.device_type, wgpu::DeviceType::IntegratedGpu),
                "integrated flag must mirror IntegratedGpu device type"
            );
        }
    }
}
