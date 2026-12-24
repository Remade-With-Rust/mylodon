//! Which card the SPIR-V lowering would run on, whether it can, and how much memory it has:
//! asked before a model is loaded ([`card`]) and after ([`super::Device::memory`]).

use mylodon_core::Error;

use super::dev;

/// The features every kernel needs: our SPIR-V handed over as it is, subgroup operations, and
/// `shaderInt16` with 16-bit storage (the module declares both for its `bf16` entry).
pub(super) const NEEDS: wgpu::Features =
    wgpu::Features::PASSTHROUGH_SHADERS.union(wgpu::Features::SUBGROUP).union(wgpu::Features::SHADER_I16);

/// What the tensor-core kernels need besides.
pub(super) const COOP: wgpu::Features =
    wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX.union(wgpu::Features::SHADER_F16);

/// PCI vendor of Intel, whose integrated GPU gave wrong `bf16` results.
const INTEL: u32 = 0x8086;

/// The one card the kernels' outputs have been checked on.
const TESTED: &str = "NVIDIA GeForce RTX 4060 Laptop GPU";

/// A card's memory in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Memory {
    /// The largest device-local heap (on an integrated GPU, a share of the machine's memory).
    pub total: u64,
    /// What this process can still take of it, as the driver sees it now; `None` where the driver
    /// has no `VK_EXT_memory_budget`. Memory the allocator holds for reuse counts as taken.
    pub free: Option<u64>,
}

/// The card [`super::Device::open`] would take.
#[derive(Clone, Debug)]
pub struct Card {
    /// Its name, as the driver gives it.
    pub name: String,
    /// PCI vendor (`0x10de` NVIDIA, `0x1002` AMD, `0x8086` Intel).
    pub vendor: u32,
    /// PCI device.
    pub device: u32,
    /// The driver's name.
    pub driver: String,
    /// The driver's version text.
    pub driver_info: String,
    /// The fewest and the most lanes the driver may run together.
    pub subgroup: (u32, u32),
    /// Its memory; `None` where the driver cannot be asked.
    pub memory: Option<Memory>,
    /// It has the tensor cores our fast kernels use; without them serving is many times slower.
    pub fast: bool,
    /// Its outputs have been checked. On any other card, check a known prompt's answer first.
    pub tested: bool,
    /// Why it must not be used; `None` if it can be.
    pub refused: Option<String>,
}

/// The adapter to run on: with `MYLODON_VK_ADAPTER`, the one whose name contains it (a machine's
/// second card -- an integrated GPU beside a discrete one); unset, the high-performance one.
pub(super) fn adapter() -> Result<wgpu::Adapter, Error> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    match std::env::var("MYLODON_VK_ADAPTER") {
        Ok(want) if !want.is_empty() => {
            let all = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
            let names: Vec<String> = all.iter().map(|a| a.get_info().name).collect();
            all.into_iter()
                .find(|a| a.get_info().name.to_lowercase().contains(&want.to_lowercase()))
                .ok_or_else(|| dev(&format!("no Vulkan adapter named like {want:?} among {names:?}")))
        }
        _ => pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| dev(&format!("no Vulkan adapter: {e}"))),
    }
}

/// The adapter can run the tensor-core kernels: [`COOP`], the 16 x 16 x 16 `f16` -> `f32`
/// configuration, and subgroups of exactly 32 (a kernel's four subgroups a 128-lane workgroup).
pub(super) fn has_coop(adapter: &wgpu::Adapter) -> bool {
    let info = adapter.get_info();
    adapter.features().contains(COOP)
        && (info.subgroup_min_size, info.subgroup_max_size) == (32, 32)
        && adapter.cooperative_matrix_properties().iter().any(|c| {
            (c.m_size, c.n_size, c.k_size) == (16, 16, 16)
                && c.ab_type == wgpu::CooperativeScalarType::F16
                && c.cr_type == wgpu::CooperativeScalarType::F32
        })
}

/// Why a card of this vendor, with these lanes together and these features missing, must not run
/// the kernels.
fn refusal(vendor: u32, min_lanes: u32, missing: wgpu::Features) -> Option<String> {
    if !missing.is_empty() {
        return Some(format!("its driver lacks {missing:?}"));
    }
    if vendor == INTEL {
        return Some("our kernels give wrong answers on Intel GPUs".into());
    }
    // The reductions exchange values across 32 lanes (`subgroup_shuffle_xor`, masks to 16): in a
    // narrower subgroup the partner is not there, and the result is undefined.
    (min_lanes < super::LANES)
        .then(|| format!("it may run {min_lanes} lanes together, and our kernels need {}", super::LANES))
}

/// The card [`super::Device::open`] would take, looked at without opening it.
///
/// # Errors
/// [`Error::Device`] if there is no Vulkan adapter ([`super::last_vulkan_error`] says why).
pub fn card() -> Result<Card, Error> {
    let adapter = adapter()?;
    let info = adapter.get_info();
    Ok(Card {
        fast: has_coop(&adapter),
        tested: info.name == TESTED,
        refused: refusal(info.vendor, info.subgroup_min_size, NEEDS.difference(adapter.features())),
        memory: memory(&adapter),
        subgroup: (info.subgroup_min_size, info.subgroup_max_size),
        vendor: info.vendor,
        device: info.device,
        name: info.name,
        driver: info.driver,
        driver_info: info.driver_info,
    })
}

/// The adapter's memory now.
pub(super) fn memory(adapter: &wgpu::Adapter) -> Option<Memory> {
    // SAFETY: the adapter is only read (its handles and its extension list) and outlives the guard;
    // nothing of it is destroyed.
    let raw = unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }?;
    let caps = raw.physical_device_capabilities();
    // `vkGetPhysicalDeviceMemoryProperties2` is core from 1.1.
    if caps.properties().api_version < ash::vk::API_VERSION_1_1 {
        return None;
    }
    let budgeted = caps.supports_extension(ash::ext::memory_budget::NAME);
    let mut budget = ash::vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut props = ash::vk::PhysicalDeviceMemoryProperties2::default();
    if budgeted {
        props = props.push_next(&mut budget);
    }
    // SAFETY: the physical device belongs to this instance, both alive behind `raw`; the call is
    // core in the version checked above, and the budget struct is chained only where the device has
    // its extension.
    unsafe {
        raw.shared_instance()
            .raw_instance()
            .get_physical_device_memory_properties2(raw.raw_physical_device(), &mut props);
    }
    let found = props.memory_properties;
    let (heap, total) = found
        .memory_heaps_as_slice()
        .iter()
        .enumerate()
        .filter(|(_, h)| h.flags.contains(ash::vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|(i, h)| (i, h.size))
        .max_by_key(|&(_, size)| size)?;
    let free = budgeted.then(|| budget.heap_budget[heap].saturating_sub(budget.heap_usage[heap]));
    Some(Memory { total, free })
}

