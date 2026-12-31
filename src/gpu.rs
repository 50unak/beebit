//! Pure-Rust, zero-external-crate dynamic OpenCL 1.2 GPU backend (`src/gpu.rs`).
//!
//! Dynamically loads `OpenCL.dll` (Windows) / `libOpenCL.so.1` (Linux) at runtime without an SDK
//! or bundled DLLs. Supports hybrid GPU + CPU layer offload (`--gpu-layers auto|all|0|N`).
//! In `auto` mode, a card that a short measurement finds slower than the CPU is skipped automatically so CPU speed is never regressed.
//!
//! Each BeeBit `Tile4x256*` super-tile (`Q4`, `I2S`, `Q6`, `Q8`) stores 32 contiguous elements per
//! row for coalesced 32-lane warp/wavefront loads without repacking.

use crate::engine::{KvCache, LayerDims, ModelConfig, RopeTables};
use crate::gdn::{GdnDims, GdnLayer};
use crate::gguf::{GgmlType, KVALUES_IQ4NL};
use crate::memory::AlignedBytes;
use crate::moe::{ExpertSource, MoeFfn, MoeGating, MoeParams, MoeScratch};
use crate::simd::{
    gemv_tile4_q4, quantize_f32_to_q8k, tiles_from_bytes, Q8KBlock, RowFormat, KV_Q8_GROUP, RowMatrixQ8, TileFormat, Tile4x256Q4,
    Tile4x256Q4_0, Tile4x256Q4_1, Tile4x256Q5K, Tile4x256Q5_0, Tile4x256Q6, Tile4x256Q8, Tile4x256Q8_0, Tile4x256IQ2S, Tile4x256IQ2XS, Tile4x256IQ2XXS, Tile4x256IQ3S, Tile4x256IQ3XXS, Tile4x256IQ4NL, Tile4x256IQ4XS, Tile4x256Q2K, Tile4x256Q3K,
    TiledMatrix,
};
use crate::threadpool::SubCorePool;
use crate::tmac::{gemv_tile4_i2s_w158a8, ActI8, Tile4x256I2S};
#[cfg(all(unix, not(target_env = "musl")))]
use std::ffi::c_int;
use std::ffi::{c_char, c_void, CStr, CString};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::ptr;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

// ============================================================================
// OPENCL 1.2 C ABI CONSTANTS & DYNAMIC FUNCTION TABLE
// ============================================================================

type ClInt = i32;
type ClUint = u32;
type ClUlong = u64;
type ClBool = u32;
type ClPlatformId = *mut c_void;
type ClDeviceId = *mut c_void;
type ClContext = *mut c_void;
type ClCommandQueue = *mut c_void;
type ClProgram = *mut c_void;
type ClKernel = *mut c_void;
type ClMem = *mut c_void;
type ClEvent = *mut c_void;

const CL_SUCCESS: ClInt = 0;
const CL_DEVICE_TYPE_GPU: ClUlong = 1 << 2;

const CL_DEVICE_MAX_COMPUTE_UNITS: ClUint = 0x1002;
const CL_DEVICE_MAX_WORK_GROUP_SIZE: ClUint = 0x1004;
const CL_DEVICE_MAX_MEM_ALLOC_SIZE: ClUint = 0x1010;
const CL_DEVICE_GLOBAL_MEM_SIZE: ClUint = 0x101F;
const CL_DEVICE_LOCAL_MEM_SIZE: ClUint = 0x1023;
const CL_DEVICE_NAME: ClUint = 0x102B;
const CL_DEVICE_VENDOR: ClUint = 0x102C;
const CL_DEVICE_HOST_UNIFIED_MEMORY: ClUint = 0x1035;

const CL_PROGRAM_BUILD_LOG: ClUint = 0x1183;

const CL_MEM_READ_WRITE: ClUlong = 1 << 0;
const CL_MEM_READ_ONLY: ClUlong = 1 << 2;
const CL_MEM_COPY_HOST_PTR: ClUlong = 1 << 5;

const CL_EVENT_COMMAND_EXECUTION_STATUS: ClUint = 0x11D3;

const CL_TRUE: ClBool = 1;
const CL_FALSE: ClBool = 0;

#[cfg(windows)]
extern "system" {
    fn LoadLibraryA(lpLibFileName: *const c_char) -> *mut c_void;
    fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
}

#[cfg(all(unix, not(target_env = "musl")))]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[allow(non_snake_case)]
struct OpenClApi {
    clGetPlatformIDs: unsafe extern "system" fn(ClUint, *mut ClPlatformId, *mut ClUint) -> ClInt,
    clGetDeviceIDs:
        unsafe extern "system" fn(ClPlatformId, ClUlong, ClUint, *mut ClDeviceId, *mut ClUint) -> ClInt,
    clGetDeviceInfo:
        unsafe extern "system" fn(ClDeviceId, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    clCreateContext: unsafe extern "system" fn(
        *const isize,
        ClUint,
        *const ClDeviceId,
        *const c_void,
        *mut c_void,
        *mut ClInt,
    ) -> ClContext,
    clReleaseContext: unsafe extern "system" fn(ClContext) -> ClInt,
    clCreateCommandQueue:
        unsafe extern "system" fn(ClContext, ClDeviceId, ClUlong, *mut ClInt) -> ClCommandQueue,
    clReleaseCommandQueue: unsafe extern "system" fn(ClCommandQueue) -> ClInt,
    clFinish: unsafe extern "system" fn(ClCommandQueue) -> ClInt,
    clCreateProgramWithSource: unsafe extern "system" fn(
        ClContext,
        ClUint,
        *const *const c_char,
        *const usize,
        *mut ClInt,
    ) -> ClProgram,
    clBuildProgram: unsafe extern "system" fn(
        ClProgram,
        ClUint,
        *const ClDeviceId,
        *const c_char,
        *const c_void,
        *mut c_void,
    ) -> ClInt,
    clGetProgramBuildInfo: unsafe extern "system" fn(
        ClProgram,
        ClDeviceId,
        ClUint,
        usize,
        *mut c_void,
        *mut usize,
    ) -> ClInt,
    clReleaseProgram: unsafe extern "system" fn(ClProgram) -> ClInt,
    clCreateKernel:
        unsafe extern "system" fn(ClProgram, *const c_char, *mut ClInt) -> ClKernel,
    clSetKernelArg:
        unsafe extern "system" fn(ClKernel, ClUint, usize, *const c_void) -> ClInt,
    clEnqueueNDRangeKernel: unsafe extern "system" fn(
        ClCommandQueue,
        ClKernel,
        ClUint,
        *const usize,
        *const usize,
        *const usize,
        ClUint,
        *const c_void,
        *mut c_void,
    ) -> ClInt,
    clReleaseKernel: unsafe extern "system" fn(ClKernel) -> ClInt,
    clCreateBuffer:
        unsafe extern "system" fn(ClContext, ClUlong, usize, *mut c_void, *mut ClInt) -> ClMem,
    clEnqueueWriteBuffer: unsafe extern "system" fn(
        ClCommandQueue,
        ClMem,
        ClBool,
        usize,
        usize,
        *const c_void,
        ClUint,
        *const c_void,
        *mut c_void,
    ) -> ClInt,
    clEnqueueReadBuffer: unsafe extern "system" fn(
        ClCommandQueue,
        ClMem,
        ClBool,
        usize,
        usize,
        *mut c_void,
        ClUint,
        *const c_void,
        *mut c_void,
    ) -> ClInt,
    clReleaseMemObject: unsafe extern "system" fn(ClMem) -> ClInt,
    clFlush: unsafe extern "system" fn(ClCommandQueue) -> ClInt,
    clGetEventInfo: unsafe extern "system" fn(ClEvent, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    clReleaseEvent: unsafe extern "system" fn(ClEvent) -> ClInt,
    clEnqueueMarkerWithWaitList:
        unsafe extern "system" fn(ClCommandQueue, ClUint, *const ClEvent, *mut ClEvent) -> ClInt,
    clCreateUserEvent: unsafe extern "system" fn(ClContext, *mut ClInt) -> ClEvent,
    /// The first error of a running card, 0 while it works.
    fault: AtomicI32,
}

unsafe impl Send for OpenClApi {}
unsafe impl Sync for OpenClApi {}

impl OpenClApi {
    fn load() -> Option<Self> {
        unsafe {
            let lib = load_opencl_lib()?;
            macro_rules! sym {
                ($name:literal) => {{
                    let p = get_proc(lib, concat!($name, "\0"));
                    if p.is_null() {
                        return None;
                    }
                    std::mem::transmute(p)
                }};
            }
            Some(Self {
                clGetPlatformIDs: sym!("clGetPlatformIDs"),
                clGetDeviceIDs: sym!("clGetDeviceIDs"),
                clGetDeviceInfo: sym!("clGetDeviceInfo"),
                clCreateContext: sym!("clCreateContext"),
                clReleaseContext: sym!("clReleaseContext"),
                clCreateCommandQueue: sym!("clCreateCommandQueue"),
                clReleaseCommandQueue: sym!("clReleaseCommandQueue"),
                clFinish: sym!("clFinish"),
                clCreateProgramWithSource: sym!("clCreateProgramWithSource"),
                clBuildProgram: sym!("clBuildProgram"),
                clGetProgramBuildInfo: sym!("clGetProgramBuildInfo"),
                clReleaseProgram: sym!("clReleaseProgram"),
                clCreateKernel: sym!("clCreateKernel"),
                clSetKernelArg: sym!("clSetKernelArg"),
                clEnqueueNDRangeKernel: sym!("clEnqueueNDRangeKernel"),
                clReleaseKernel: sym!("clReleaseKernel"),
                clCreateBuffer: sym!("clCreateBuffer"),
                clEnqueueWriteBuffer: sym!("clEnqueueWriteBuffer"),
                clEnqueueReadBuffer: sym!("clEnqueueReadBuffer"),
                clReleaseMemObject: sym!("clReleaseMemObject"),
                clFlush: sym!("clFlush"),
                clGetEventInfo: sym!("clGetEventInfo"),
                clReleaseEvent: sym!("clReleaseEvent"),
                clEnqueueMarkerWithWaitList: sym!("clEnqueueMarkerWithWaitList"),
                clCreateUserEvent: sym!("clCreateUserEvent"),
                fault: AtomicI32::new(0),
            })
        }
    }
}

/// `OpenClApi::fault` when the card gave no error but no answer either.
const NO_ANSWER: i32 = i32::MIN;
/// A card that does not finish one layer (or one token) in this time has stopped.
const NO_ANSWER_AFTER: Duration = Duration::from_secs(20);
/// The same for the short measurement at the start, which takes milliseconds.
const PROBE_ANSWER_AFTER: Duration = Duration::from_secs(5);

impl OpenClApi {
    fn stopped(&self) -> bool {
        self.fault.load(Ordering::Relaxed) != 0
    }

    /// Keeps the first error; `true` when there was none.
    fn check(&self, err: ClInt) -> bool {
        if err != CL_SUCCESS {
            let _ = self.fault.compare_exchange(0, err, Ordering::Relaxed, Ordering::Relaxed);
        }
        err == CL_SUCCESS
    }

    /// Waits for a command that was sent to the card (`clFlush` first). The waiting is done here and not inside the
    /// driver, which may never come back when the card is reset. `false`: the card has stopped.
    unsafe fn wait_event(&self, ev: ClEvent, limit: Duration) -> bool {
        let (mut waited, mut last) = (Duration::ZERO, Instant::now());
        loop {
            let mut state: ClInt = 0;
            let p = &mut state as *mut ClInt as *mut c_void;
            let err = (self.clGetEventInfo)(ev, CL_EVENT_COMMAND_EXECUTION_STATUS, 4, p, ptr::null_mut());
            // A finished command is 0, a waiting one more, a failed one less.
            if !self.check(err) || !self.check(state.min(0)) {
                return false;
            }
            if state == 0 {
                let _ = (self.clReleaseEvent)(ev);
                return true;
            }
            if waited < Duration::from_millis(50) {
                std::thread::yield_now();
            } else {
                std::thread::sleep(Duration::from_millis(1));
            }
            // A computer that slept in between must not look like a card that did.
            waited += last.elapsed().min(Duration::from_millis(100));
            last = Instant::now();
            if waited > limit {
                return self.check(NO_ANSWER);
            }
        }
    }
}

unsafe fn load_opencl_lib() -> Option<*mut c_void> {
    #[cfg(windows)]
    {
        let h = LoadLibraryA(b"OpenCL.dll\0".as_ptr() as *const c_char);
        if h.is_null() { None } else { Some(h) }
    }
    #[cfg(all(unix, not(target_env = "musl")))]
    {
        for name in [b"libOpenCL.so.1\0".as_slice(), b"libOpenCL.so\0".as_slice()] {
            let h = dlopen(name.as_ptr() as *const c_char, 1);
            if !h.is_null() {
                return Some(h);
            }
        }
        None
    }
    #[cfg(all(unix, target_env = "musl"))]
    {
        // Static musl binaries cannot dlopen dynamic OpenCL ICD libraries; fall back to CPU cleanly.
        None
    }
}

unsafe fn get_proc(lib: *mut c_void, name_nul: &str) -> *mut c_void {
    #[cfg(windows)]
    {
        GetProcAddress(lib, name_nul.as_ptr() as *const c_char)
    }
    #[cfg(all(unix, not(target_env = "musl")))]
    {
        dlsym(lib, name_nul.as_ptr() as *const c_char)
    }
    #[cfg(all(unix, target_env = "musl"))]
    {
        let _ = (lib, name_nul);
        std::ptr::null_mut()
    }
}

// ============================================================================
// DEVICE DISCOVERY & UNIVERSAL HARDWARE CAPABILITY INFO
// ============================================================================

#[derive(Debug, Clone)]
pub struct GpuDeviceInfo {
    pub index: usize,
    pub name: String,
    pub vendor: String,
    pub vram_bytes: u64,
    pub max_alloc_bytes: u64,
    pub compute_units: u32,
    pub max_wg_size: usize,
    pub is_unified_memory: bool,
    device_id: ClDeviceId,
}

unsafe impl Send for GpuDeviceInfo {}
unsafe impl Sync for GpuDeviceInfo {}

impl GpuDeviceInfo {
    /// Whether BeeBit was tried on cards of this maker. `auto` takes no others: a wrong answer is worse than a slow one.
    pub fn is_tested(&self) -> bool {
        let v = self.vendor.to_ascii_lowercase();
        v.contains("nvidia") || v.contains("intel")
    }

    /// Whether `mode` may take this card without being told its number.
    fn allowed(&self, mode: GpuLayersMode) -> bool {
        !self.is_unified_memory && (mode != GpuLayersMode::Auto || self.is_tested())
    }

    /// The best card has the largest value.
    fn rank(&self) -> (bool, u64) {
        (self.is_tested(), self.vram_bytes.saturating_mul(self.compute_units as u64))
    }

    /// Tokens of a prompt that are read at once. A small matrix gives too few groups for a card with many units,
    /// more tokens fill them; on a small card they would only take memory.
    fn batch_tokens(&self) -> usize {
        if let Some(n) = std::env::var("BEEBIT_GPU_BATCH").ok().and_then(|v| v.parse().ok()) {
            return n;
        }
        if self.is_unified_memory || self.compute_units < 8 { 64 } else { 128 }
    }

    /// Safe usable VRAM budget leaving display/driver headroom for any GPU (2 GB MX230 -> 24 GB RTX).
    pub fn safe_vram_budget(&self) -> usize {
        let total = self.vram_bytes as usize;
        if total <= 384 * 1024 * 1024 {
            return 0;
        }
        // The screen, other programs and the driver need some, but not more on a larger card.
        let others = (total * 18 / 100).clamp(256 << 20, 1280 << 20);
        total.saturating_sub(others)
    }
}

/// Discovers all OpenCL GPUs on the system (NVIDIA, AMD, Intel, etc.) without any external SDK.
/// Why there is no card to use. The static Linux file cannot load a driver, whatever is in the computer.
pub fn no_card_reason() -> &'static str {
    if cfg!(all(unix, target_env = "musl")) {
        "This BeeBit file runs on every Linux but cannot use a graphics card. The file that can is beebit-linux-x64-gpu.tar.gz"
    } else {
        "No OpenCL GPU detected on this machine"
    }
}

/// The card that is taken when the user asks for one without a number.
pub fn best_card() -> Option<GpuDeviceInfo> {
    list_gpu_devices().into_iter().max_by_key(|d| (!d.is_unified_memory, d.rank()))
}

pub fn list_gpu_devices() -> Vec<GpuDeviceInfo> {
    let Some(api) = OpenClApi::load() else {
        return Vec::new();
    };
    list_gpu_devices_with_api(&api)
}

fn list_gpu_devices_with_api(api: &OpenClApi) -> Vec<GpuDeviceInfo> {
    let mut out = Vec::new();
    unsafe {
        let mut n_plat: ClUint = 0;
        if (api.clGetPlatformIDs)(0, ptr::null_mut(), &mut n_plat) != CL_SUCCESS || n_plat == 0 {
            return out;
        }
        let mut plats = vec![ptr::null_mut(); n_plat as usize];
        if (api.clGetPlatformIDs)(n_plat, plats.as_mut_ptr(), ptr::null_mut()) != CL_SUCCESS {
            return out;
        }
        for &plat in &plats {
            let mut n_dev: ClUint = 0;
            if (api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, 0, ptr::null_mut(), &mut n_dev)
                != CL_SUCCESS
                || n_dev == 0
            {
                continue;
            }
            let mut devs = vec![ptr::null_mut(); n_dev as usize];
            if (api.clGetDeviceIDs)(
                plat,
                CL_DEVICE_TYPE_GPU,
                n_dev,
                devs.as_mut_ptr(),
                ptr::null_mut(),
            ) != CL_SUCCESS
            {
                continue;
            }
            for &dev in &devs {
                let name = query_device_string(api, dev, CL_DEVICE_NAME);
                let vendor = query_device_string(api, dev, CL_DEVICE_VENDOR);
                let mut vram_bytes: ClUlong = 0;
                let mut max_alloc_bytes: ClUlong = 0;
                let mut compute_units: ClUint = 1;
                let mut max_wg_size: usize = 64;
                let mut unified: ClBool = 0;
                let _ = (api.clGetDeviceInfo)(
                    dev,
                    CL_DEVICE_GLOBAL_MEM_SIZE,
                    std::mem::size_of::<ClUlong>(),
                    &mut vram_bytes as *mut _ as *mut c_void,
                    ptr::null_mut(),
                );
                let _ = (api.clGetDeviceInfo)(
                    dev,
                    CL_DEVICE_MAX_MEM_ALLOC_SIZE,
                    std::mem::size_of::<ClUlong>(),
                    &mut max_alloc_bytes as *mut _ as *mut c_void,
                    ptr::null_mut(),
                );
                let _ = (api.clGetDeviceInfo)(
                    dev,
                    CL_DEVICE_MAX_COMPUTE_UNITS,
                    std::mem::size_of::<ClUint>(),
                    &mut compute_units as *mut _ as *mut c_void,
                    ptr::null_mut(),
                );
                let _ = (api.clGetDeviceInfo)(
                    dev,
                    CL_DEVICE_MAX_WORK_GROUP_SIZE,
                    std::mem::size_of::<usize>(),
                    &mut max_wg_size as *mut _ as *mut c_void,
                    ptr::null_mut(),
                );
                let _ = (api.clGetDeviceInfo)(
                    dev,
                    CL_DEVICE_HOST_UNIFIED_MEMORY,
                    std::mem::size_of::<ClBool>(),
                    &mut unified as *mut _ as *mut c_void,
                    ptr::null_mut(),
                );
                let idx = out.len();
                out.push(GpuDeviceInfo {
                    index: idx,
                    name,
                    vendor,
                    vram_bytes,
                    max_alloc_bytes,
                    compute_units,
                    max_wg_size,
                    is_unified_memory: unified != 0,
                    device_id: dev,
                });
            }
        }
    }
    out
}

unsafe fn query_device_string(api: &OpenClApi, dev: ClDeviceId, param: ClUint) -> String {
    let mut len: usize = 0;
    if (api.clGetDeviceInfo)(dev, param, 0, ptr::null_mut(), &mut len) != CL_SUCCESS || len == 0 {
        return String::new();
    }
    let mut buf = vec![0u8; len];
    if (api.clGetDeviceInfo)(dev, param, len, buf.as_mut_ptr() as *mut c_void, ptr::null_mut())
        != CL_SUCCESS
    {
        return String::new();
    }
    CStr::from_bytes_until_nul(&buf)
        .map(|s| s.to_string_lossy().trim().to_string())
        .unwrap_or_else(|_| String::from_utf8_lossy(&buf).trim().to_string())
}

/// GPU offload policy requested by CLI / API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuLayersMode {
    /// Force pure CPU (0 GPU layers).
    CpuOnly,
    /// Auto-select GPU only if a dedicated GPU is measurably faster than CPU (never regresses speed).
    Auto,
    /// Force offloading as many layers + LM-head as fit safely in VRAM (useful on low-CU laptop GPUs
    /// like MX230 when the priority is minimizing system RAM usage rather than peak tok/s).
    All,
    /// Offload up to `n` layers on GPU (works on discrete OR integrated GPUs).
    Exact(usize),
}

// ============================================================================
// GPU BUFFER & KERNEL WRAPPERS (RAII)
// ============================================================================

struct GpuBuf {
    mem: ClMem,
    bytes: usize,
}

#[derive(Clone, Copy)]
enum GpuMatKind {
    Q4,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5K,
    I2S { scale: f32 },
    Q6,
    Q8,
    Q3K,
    Q2K,
    IQ4XS,
    IQ2XXS,
    IQ2XS,
    IQ2S,
    IQ3XXS,
    IQ3S,
    Q8_0,
    Q5_1,
    IQ4NL,
}

/// Number of `GpuMatKind`s.
const N_KINDS: usize = 19;

impl GpuMatKind {
    /// Place in `GpuKernels::gemv` and `gemm`, the same as in `GPU_FORMATS`.
    fn index(self) -> usize {
        match self {
            GpuMatKind::Q4 => 0,
            GpuMatKind::Q4_0 => 1,
            GpuMatKind::Q4_1 => 2,
            GpuMatKind::Q5_0 => 3,
            GpuMatKind::Q5K => 4,
            GpuMatKind::I2S { .. } => 5,
            GpuMatKind::Q6 => 6,
            GpuMatKind::Q8 => 7,
            GpuMatKind::Q3K => 8,
            GpuMatKind::Q2K => 9,
            GpuMatKind::IQ4XS => 10,
            GpuMatKind::IQ2XXS => 11,
            GpuMatKind::IQ2XS => 12,
            GpuMatKind::IQ2S => 13,
            GpuMatKind::IQ3XXS => 14,
            GpuMatKind::IQ3S => 15,
            GpuMatKind::Q8_0 => 16,
            GpuMatKind::Q5_1 => 17,
            GpuMatKind::IQ4NL => 18,
        }
    }
}

struct GpuMatrix {
    kind: GpuMatKind,
    rows: usize,
    bpr: usize,
    tile_stride: usize,
    buf: GpuBuf,
}

/// The second half of a layer.
enum GpuFfn {
    /// Gate, up and down matrices.
    Dense([GpuMatrix; 3]),
    /// All experts of the layer on the card.
    Experts(GpuExperts),
    /// Experts that did not fit: the processor computes them, the rest of the layer stays on the card.
    Host(Box<MoeFfn>),
}

struct GpuExperts {
    /// `f32` weights in tiles of 4 rows x 256, as `gemm_f32` reads them.
    router: GpuBuf,
    /// Gate, up and down: the experts one after another, `rows` is the number of rows of one.
    mats: [GpuMatrix; 3],
    /// The expert that every token uses (Qwen3.5), and the weights of the score that scales it.
    shared: Option<([GpuMatrix; 3], Option<GpuBuf>)>,
    gemma4: Option<GpuGemma4>,
}

/// See `Gemma4Moe`.
struct GpuGemma4 {
    router_norm: GpuBuf,
    expert_norm: GpuBuf,
    shared_post: GpuBuf,
    routed_post: GpuBuf,
    expert_scale: GpuBuf,
}

impl GpuGemma4 {
    fn all(&self) -> [&GpuBuf; 5] {
        [&self.router_norm, &self.expert_norm, &self.shared_post, &self.routed_post, &self.expert_scale]
    }
}

/// The first half of a layer.
enum GpuMixer {
    Attention { wq: GpuMatrix, wk: GpuMatrix, wv: GpuMatrix, kv_k: GpuBuf, kv_v: GpuBuf },
    Gdn(Box<GpuGdn>),
}

/// A Gated DeltaNet layer (Qwen3.5), see `gdn.rs`.
struct GpuGdn {
    /// `W_qkv`, `W_z`, `W_alpha` and `W_beta`.
    mats: [GpuMatrix; 4],
    conv_w: GpuBuf,
    dt_bias: GpuBuf,
    a: GpuBuf,
    norm: GpuBuf,
    /// The recurrent state, laid out as in `KvCache::rs`.
    state: GpuBuf,
}

impl GpuGdn {
    fn bufs(&self) -> [&GpuBuf; 9] {
        let [qkv, z, alpha, beta] = &self.mats;
        [&qkv.buf, &z.buf, &alpha.buf, &beta.buf, &self.conv_w, &self.dt_bias, &self.a, &self.norm, &self.state]
    }
}

struct GdnKernels {
    program: ClProgram,
    conv: ClKernel,
    keep: ClKernel,
    delta: ClKernel,
    out: ClKernel,
    /// Rows of the state in one group of `delta`.
    rows: usize,
}

/// Buffers for a batch of tokens in a Gated DeltaNet layer.
struct GdnBufs {
    /// Results of the four matrices.
    parts: [GpuBuf; 4],
    /// `qkv` after the convolution.
    conv: GpuBuf,
    /// Input of `W_out`.
    o: GpuBuf,
}

impl GdnBufs {
    fn new(api: &OpenClApi, ctx: ClContext, g: &GdnDims, b: usize, used: &mut usize) -> Result<Self, String> {
        let mut new = |n: usize| alloc_rw(api, ctx, b * n * 4, used);
        Ok(Self {
            parts: [new(g.conv_dim())?, new(g.value_dim())?, new(g.n_v)?, new(g.n_v)?],
            conv: new(g.conv_dim())?,
            o: new(g.value_dim())?,
        })
    }

    fn all(&self) -> [&GpuBuf; 6] {
        let [qkv, z, alpha, beta] = &self.parts;
        [qkv, z, alpha, beta, &self.conv, &self.o]
    }
}

struct GpuLayer {
    attn_norm: GpuBuf,
    q_norm: Option<GpuBuf>,
    k_norm: Option<GpuBuf>,
    q_bias: Option<GpuBuf>,
    k_bias: Option<GpuBuf>,
    v_bias: Option<GpuBuf>,
    attn_sub_norm: Option<GpuBuf>,
    ffn_norm: GpuBuf,
    ffn_sub_norm: Option<GpuBuf>,
    /// Norms of what attention and the feed-forward half give, before it is added (Muse).
    post_attn_norm: Option<GpuBuf>,
    post_ffn_norm: Option<GpuBuf>,
    /// The result of attention is multiplied by the sigmoid of its product (Muse).
    attn_gate: Option<GpuMatrix>,
    mixer: GpuMixer,
    /// The matrix after attention or the Gated DeltaNet.
    wo: GpuMatrix,
    /// `None` only while the layer is being loaded.
    ffn: Option<GpuFfn>,
    dims: LayerDims,
    /// Place of its kernels in `GpuKernels::attn`.
    attn: usize,
    /// Factor on the hidden state after the layer (Gemma 4).
    gain: f32,
}

struct GpuLmHead {
    vocab_size: usize,
    row_bytes: usize,
    weights: HeadWeights,
    output_norm: GpuBuf,
    logits: GpuBuf,
    partial_ids: GpuBuf,
    partial_vals: GpuBuf,
    n_groups: usize,
}

enum HeadWeights {
    /// `Q8_0` rows as they are in the file.
    Rows(GpuBuf),
    /// `Q6_K` as tiles, multiplied like any other matrix.
    Tiles(GpuMatrix),
}

impl HeadWeights {
    fn mem(&self) -> ClMem {
        match self {
            Self::Rows(b) => b.mem,
            Self::Tiles(m) => m.buf.mem,
        }
    }
}

/// Kernels with whole-number dot products, only where the card has the instruction. See `DOT_SRC`.
struct DotKernels {
    program: ClProgram,
    quant: ClKernel,
    /// One token and a few, by `GpuMatKind::index` and as in `FEW_TOKENS`; null for formats that stay with the float kernels.
    few: [[ClKernel; 4]; N_KINDS],
    /// Many tokens at once, by group size as in `DOT_TOKENS`.
    gemm: [[ClKernel; 2]; N_KINDS],
    /// The same for tokens grouped by expert: one token, and up to `EXPERT_TOKENS` of one expert.
    expert: [[ClKernel; 2]; N_KINDS],
}

/// Tokens that `DOT_SRC` takes. Whatever is computed for `FEW` tokens or less has the same bits as one by one.
const FEW_TOKENS: [usize; 4] = [1, 2, 4, 8];

/// Most tokens of a step that checks guesses.
pub const FEW: usize = 8;

/// Tokens in one group of `DOT_MANY_SRC`.
const DOT_TOKENS: [usize; 2] = [64, 16];

/// Tokens of one expert that a group of the kernels takes.
const EXPERT_TOKENS: usize = 16;

/// Kernels for mixture-of-experts layers, see `MOE_SRC`.
struct MoeKernels {
    route_one: ClKernel,
    route_many: ClKernel,
    select: ClKernel,
    group: ClKernel,
    sum: ClKernel,
    add: ClKernel,
    scale: ClKernel,
    /// `GpuKernels::gemm` for tokens grouped by expert.
    gemm: [ClKernel; N_KINDS],
}

/// Attention for one shape of heads: a program of its own, because the shape is fixed when it is built.
struct AttnKernels {
    program: ClProgram,
    qk_rope_kv: ClKernel,
    gqa_attn: ClKernel,
    /// Attention of many tokens at once; null when the head size or the local memory does not allow it.
    attn_batch: ClKernel,
    /// The same for one token, see `ATTN_ONE_SRC`.
    attn_one: ClKernel,
    attn_join: ClKernel,
    /// Queries in one group of `attn_batch`.
    attn_nq: usize,
}

/// Head size, queries that share a head of the past, and with a past in 8 bits the place of its scales.
type HeadShape = (usize, usize, Option<usize>);

fn head_shape(cfg: &ModelConfig, ld: &LayerDims) -> HeadShape {
    (ld.head_dim, ld.num_heads / ld.num_kv_heads.max(1), cfg.kv_q8.then_some(cfg.max_seq_len * ld.kv_dim()))
}

/// The different shapes of the model. Gemma 4 has two, the others one.
fn attn_shapes(cfg: &ModelConfig) -> Vec<HeadShape> {
    let mut all = Vec::new();
    for s in cfg.layer_dims.iter().filter(|ld| !ld.recurrent).map(|ld| head_shape(cfg, ld)) {
        if !all.contains(&s) {
            all.push(s);
        }
    }
    all
}

struct GpuKernels {
    dot: Option<DotKernels>,
    moe: Option<MoeKernels>,
    rmsnorm: ClKernel,
    /// One token, by `GpuMatKind::index`.
    gemv: [ClKernel; N_KINDS],
    /// Many tokens at once.
    gemm: [ClKernel; N_KINDS],
    /// By shape of the heads, see `attn_shapes`.
    attn: Vec<AttnKernels>,
    act_mul: ClKernel,
    embed_q8: ClKernel,
    embed_q6: ClKernel,
    logits_q8: ClKernel,
    argmax: ClKernel,
}

impl GpuKernels {
    unsafe fn release(&self, api: &OpenClApi) {
        for k in [
            self.rmsnorm,
            self.act_mul,
            self.embed_q8,
            self.embed_q6,
            self.logits_q8,
            self.argmax,
        ]
        .into_iter()
        .chain(self.gemv)
        .chain(self.gemm)
        .chain(self.attn.iter().flat_map(|a| [a.qk_rope_kv, a.gqa_attn, a.attn_batch, a.attn_one, a.attn_join]))
        .chain(self.dot.iter().flat_map(|d| d.gemm.into_iter().chain(d.expert).flatten().chain(d.few.into_iter().flatten()).chain([d.quant])))
        .chain(self.moe.iter().flat_map(|m| m.gemm.into_iter().chain([m.route_one, m.route_many, m.select, m.group, m.sum, m.add, m.scale])))
        {
            if !k.is_null() {
                let _ = (api.clReleaseKernel)(k);
            }
        }
        for p in self.dot.iter().map(|d| d.program).chain(self.attn.iter().map(|a| a.program)) {
            let _ = (api.clReleaseProgram)(p);
        }
    }
}

/// Buffers for the experts of a batch. A slot is one token at one of its experts; slots are sorted by expert.
struct MoeBufs {
    logits: GpuBuf,
    /// Experts of every token and their weights, best first.
    chosen: GpuBuf,
    weights: GpuBuf,
    /// Token of every slot.
    token_of: GpuBuf,
    /// Slot of every entry of `chosen`.
    slot_of: GpuBuf,
    /// 0, 1, 2, ...: the results of gate and up are already in the order of the slots.
    same: GpuBuf,
    /// Expert, first slot and number of slots, up to `EXPERT_TOKENS`.
    tasks: GpuBuf,
    /// Results of the slots.
    y: GpuBuf,
    /// Shared and routed experts together, before their norm (Gemma 4).
    both: Option<GpuBuf>,
}

impl MoeBufs {
    fn new(api: &OpenClApi, ctx: ClContext, p: &MoeParams, d: usize, b: usize, used: &mut usize) -> Result<Self, String> {
        let slots = b * p.n_used;
        let same: Vec<u8> = (0..slots as u32).flat_map(u32::to_le_bytes).collect();
        Ok(Self {
            logits: alloc_rw(api, ctx, b * p.n_expert * 4, used)?,
            chosen: alloc_rw(api, ctx, slots * 4, used)?,
            weights: alloc_rw(api, ctx, slots * 4, used)?,
            token_of: alloc_rw(api, ctx, slots * 4, used)?,
            slot_of: alloc_rw(api, ctx, slots * 4, used)?,
            same: alloc_copy_bytes(api, ctx, &same, used)?,
            tasks: alloc_rw(api, ctx, slots * 12, used)?,
            y: alloc_rw(api, ctx, slots * d * 4, used)?,
            both: p.gemma4.then(|| alloc_rw(api, ctx, b * d * 4, used)).transpose()?,
        })
    }

    fn all(&self) -> impl Iterator<Item = &GpuBuf> {
        [&self.logits, &self.chosen, &self.weights, &self.token_of, &self.slot_of, &self.same, &self.tasks, &self.y].into_iter().chain(&self.both)
    }
}

/// Width of the feed-forward buffers for one token: a dense layer, or all experts of a token.
fn ffn_width(cfg: &ModelConfig, moe: Option<&MoeParams>) -> usize {
    // The gate of the attention output waits in the same buffer.
    let gate = if cfg.attn_out_gate { cfg.q_dim.next_multiple_of(256) } else { 0 };
    let widest = cfg.layer_dims.iter().map(|ld| ld.ffn).max().unwrap_or(0).max(cfg.intermediate_size);
    let dense = widest.next_multiple_of(256).max(gate);
    dense.max(moe.map_or(0, |p| p.n_used * p.n_ff.next_multiple_of(256)))
}

/// Longest input of a matrix.
fn quant_width(cfg: &ModelConfig, ffn: usize) -> usize {
    [cfg.hidden_size, cfg.q_dim, ffn, cfg.gdn.map_or(0, |g| g.value_dim())].iter().map(|n| n.next_multiple_of(256)).max().unwrap_or(0)
}

/// The kernels for a format of the file.
fn kind_of(t: GgmlType) -> Option<GpuMatKind> {
    Some(match t {
        GgmlType::Q4_0 => GpuMatKind::Q4_0,
        GgmlType::Q4_1 => GpuMatKind::Q4_1,
        GgmlType::Q5_0 => GpuMatKind::Q5_0,
        GgmlType::Q4K => GpuMatKind::Q4,
        GgmlType::Q5K => GpuMatKind::Q5K,
        GgmlType::Q6K => GpuMatKind::Q6,
        GgmlType::I2S => GpuMatKind::I2S { scale: 1.0 },
        GgmlType::F16 | GgmlType::BF16 | GgmlType::F32 => GpuMatKind::Q8,
        GgmlType::Q3K => GpuMatKind::Q3K,
        GgmlType::Q2K => GpuMatKind::Q2K,
        GgmlType::IQ4XS => GpuMatKind::IQ4XS,
        GgmlType::IQ2XXS => GpuMatKind::IQ2XXS,
        GgmlType::IQ2XS => GpuMatKind::IQ2XS,
        GgmlType::IQ2S => GpuMatKind::IQ2S,
        GgmlType::IQ3XXS => GpuMatKind::IQ3XXS,
        GgmlType::IQ3S => GpuMatKind::IQ3S,
        GgmlType::Q8_0 => GpuMatKind::Q8_0,
        GgmlType::Q5_1 => GpuMatKind::Q5_1,
        GgmlType::IQ4NL => GpuMatKind::IQ4NL,
        _ => return None,
    })
}

/// Bytes on the card of a matrix of the file, `None` for formats that the card does not take.
pub fn card_bytes(t: GgmlType, rows: usize, cols: usize, prefer_q4: bool) -> Option<usize> {
    let tile = match t {
        GgmlType::Q4_0 => std::mem::size_of::<Tile4x256Q4_0>(),
        GgmlType::Q4_1 => std::mem::size_of::<Tile4x256Q4_1>(),
        GgmlType::Q5_0 => std::mem::size_of::<Tile4x256Q5_0>(),
        GgmlType::Q5_1 => std::mem::size_of::<Tile4x256Q5_0>() + 64,
        GgmlType::Q4K => std::mem::size_of::<Tile4x256Q4>(),
        GgmlType::Q3K if cols % 256 == 0 => std::mem::size_of::<Tile4x256Q3K>(),
        GgmlType::Q2K if cols % 256 == 0 => std::mem::size_of::<Tile4x256Q2K>(),
        GgmlType::IQ4XS if cols % 256 == 0 => std::mem::size_of::<Tile4x256IQ4XS>(),
        GgmlType::IQ2XXS if cols % 256 == 0 => 296,
        GgmlType::IQ2XS if cols % 256 == 0 => 296,
        GgmlType::IQ2S if cols % 256 == 0 => 328,
        GgmlType::IQ3XXS if cols % 256 == 0 => 424,
        GgmlType::IQ3S if cols % 256 == 0 => 456,
        _ if prefer_q4 => return None,
        GgmlType::IQ4NL => std::mem::size_of::<Tile4x256IQ4NL>(),
        GgmlType::Q8_0 => std::mem::size_of::<Tile4x256Q8_0>(),
        GgmlType::Q5K if cols % 256 == 0 => std::mem::size_of::<Tile4x256Q5K>(),
        GgmlType::Q6K if cols % 256 == 0 => std::mem::size_of::<Tile4x256Q6>(),
        GgmlType::F16 | GgmlType::BF16 | GgmlType::F32 => std::mem::size_of::<Tile4x256Q8>(),
        _ => return None,
    };
    Some(rows.div_ceil(4) * cols.div_ceil(256) * tile)
}

/// Complete OpenCL GPU Runtime Context + Offloaded Transformer Layers + GPU KV-Cache.
pub struct GpuEngine {
    api: OpenClApi,
    pub device: GpuDeviceInfo,
    ctx: ClContext,
    queue: ClCommandQueue,
    program: ClProgram,
    kernels: GpuKernels,
    cfg: ModelConfig,
    is_norm_rope: bool,
    rope_cos: GpuBuf,
    rope_sin: GpuBuf,
    /// Cosines and sines of the layers with a window, when they have their own.
    rope_swa: Option<[GpuBuf; 2]>,
    layers: Vec<GpuLayer>,
    lm_head: Option<GpuLmHead>,
    /// Reusable GPU activation scratch buffers (dynamically resized up to `batch_cap`)
    batch_cap: usize,
    buf_x: GpuBuf,
    buf_x_norm: GpuBuf,
    buf_q: GpuBuf,
    buf_k: GpuBuf,
    buf_v: GpuBuf,
    buf_attn: GpuBuf,
    buf_gate: GpuBuf,
    buf_up: GpuBuf,
    buf_tok_ids: GpuBuf,
    /// Results of the stretches of `ATTN_ONE_SRC`.
    buf_parts: GpuBuf,
    /// Inputs in 8 bits for `DotKernels`: values, one scale for 256 values, sums of 32 values.
    buf_quant: [GpuBuf; 3],
    /// Mixture-of-experts models: the sizes, the buffers, and what the processor needs for its share.
    moe: Option<(MoeParams, MoeBufs)>,
    /// Models with Gated DeltaNet layers.
    gdn: Option<(GdnDims, GdnKernels, GdnBufs)>,
    host_scratch: RefCell<(MoeScratch, Vec<f32>, Vec<f32>)>,
    pub vram_used_bytes: usize,
    /// Commands the card has not finished, oldest first, with the bytes a write takes from us.
    pending: RefCell<VecDeque<(ClEvent, Vec<u8>)>>,
    /// Where the card writes its answers. It is ours, so a card that wakes up late cannot write into
    /// memory that serves something else by then.
    answers: RefCell<Vec<u8>>,
    /// Tokens whose keys and values are only on the card, and the position of the first one.
    rows: (usize, Vec<u32>),
    /// `BEEBIT_GPU_TEST_STOP=N`: the card stops for real before batch `N` (for tests).
    test_stop: usize,
    /// Place of `layers[0]` in the model, and whether the cards together hold all layers.
    first_layer: usize,
    whole: bool,
    /// The card with the layers after these. The last card has the head.
    next: Option<Box<GpuEngine>>,
}

unsafe impl Send for GpuEngine {}
unsafe impl Sync for GpuEngine {}

impl Drop for GpuEngine {
    fn drop(&mut self) {
        if !self.wait_until_left(0) {
            // Every call into the driver of a stopped card may hang: leave all to the end of the process.
            std::mem::forget(self.pending.take());
            std::mem::forget(self.answers.take());
            return;
        }
        // SAFETY: the card has finished, and nothing uses its objects after this.
        unsafe {
            let rel = |m: ClMem| {
                if !m.is_null() {
                    let _ = (self.api.clReleaseMemObject)(m);
                }
            };
            rel(self.rope_cos.mem);
            rel(self.rope_sin.mem);
            self.rope_swa.iter().flatten().for_each(|b| rel(b.mem));
            rel(self.buf_x.mem);
            rel(self.buf_x_norm.mem);
            rel(self.buf_q.mem);
            rel(self.buf_k.mem);
            rel(self.buf_v.mem);
            rel(self.buf_attn.mem);
            rel(self.buf_gate.mem);
            rel(self.buf_up.mem);
            rel(self.buf_tok_ids.mem);
            self.buf_quant.iter().for_each(|b| rel(b.mem));
            self.moe.iter().flat_map(|m| m.1.all()).for_each(|b| rel(b.mem));
            rel(self.buf_parts.mem);
            if let Some((_, ref k, ref bufs)) = self.gdn {
                bufs.all().iter().for_each(|b| rel(b.mem));
                for k in [k.conv, k.keep, k.delta, k.out] {
                    let _ = (self.api.clReleaseKernel)(k);
                }
                let _ = (self.api.clReleaseProgram)(k.program);
            }
            for l in &self.layers {
                rel(l.attn_norm.mem);
                if let Some(ref b) = l.q_norm { rel(b.mem); }
                if let Some(ref b) = l.k_norm { rel(b.mem); }
                if let Some(ref b) = l.q_bias { rel(b.mem); }
                if let Some(ref b) = l.k_bias { rel(b.mem); }
                if let Some(ref b) = l.v_bias { rel(b.mem); }
                if let Some(ref b) = l.attn_sub_norm { rel(b.mem); }
                rel(l.ffn_norm.mem);
                if let Some(ref b) = l.ffn_sub_norm { rel(b.mem); }
                if let Some(ref b) = l.post_attn_norm { rel(b.mem); }
                if let Some(ref b) = l.post_ffn_norm { rel(b.mem); }
                if let Some(ref m) = l.attn_gate { rel(m.buf.mem); }
                match l.mixer {
                    GpuMixer::Attention { ref wq, ref wk, ref wv, ref kv_k, ref kv_v } => {
                        [&wq.buf, &wk.buf, &wv.buf, kv_k, kv_v].iter().for_each(|b| rel(b.mem));
                    }
                    GpuMixer::Gdn(ref g) => g.bufs().iter().for_each(|b| rel(b.mem)),
                }
                rel(l.wo.buf.mem);
                match l.ffn {
                    Some(GpuFfn::Dense(ref m)) => m.iter().for_each(|m| rel(m.buf.mem)),
                    Some(GpuFfn::Experts(ref e)) => {
                        rel(e.router.mem);
                        e.mats.iter().for_each(|m| rel(m.buf.mem));
                        if let Some((ref m, ref score)) = e.shared {
                            m.iter().map(|m| &m.buf).chain(score).for_each(|b| rel(b.mem));
                        }
                        e.gemma4.iter().flat_map(GpuGemma4::all).for_each(|b| rel(b.mem));
                    }
                    Some(GpuFfn::Host(_)) | None => {}
                }
            }
            if let Some(ref h) = self.lm_head {
                rel(h.weights.mem());
                rel(h.logits.mem);
                rel(h.output_norm.mem);
                rel(h.partial_ids.mem);
                rel(h.partial_vals.mem);
            }
            self.kernels.release(&self.api);
            if !self.program.is_null() {
                let _ = (self.api.clReleaseProgram)(self.program);
            }
            if !self.queue.is_null() {
                let _ = (self.api.clReleaseCommandQueue)(self.queue);
            }
            if !self.ctx.is_null() {
                let _ = (self.api.clReleaseContext)(self.ctx);
            }
        }
    }
}

/// `BEEBIT_GPU_CARDS=0,1`: use exactly these cards, whatever fits where (for tests and measuring).
pub fn fixed_cards() -> Vec<usize> {
    std::env::var("BEEBIT_GPU_CARDS").map_or(Vec::new(), |v| v.split(',').filter_map(|n| n.trim().parse().ok()).collect())
}

/// Bytes a model may take on the card that `mode` and `device` choose, then on all cards it may be shared among.
/// Empty when it stays on the processor or the number of layers is given.
pub fn rooms_on_cards(mode: GpuLayersMode, device: Option<usize>) -> Vec<u64> {
    if !matches!(mode, GpuLayersMode::Auto | GpuLayersMode::All) {
        return Vec::new();
    }
    let devs = list_gpu_devices();
    let sum = |d: &[&GpuDeviceInfo]| d.iter().map(|d| d.safe_vram_budget() as u64).sum::<u64>();
    let named = |i: &usize| devs.iter().find(|d| d.index == *i);
    let fixed: Vec<_> = fixed_cards().iter().filter_map(named).collect();
    if !fixed.is_empty() {
        return vec![sum(&fixed)];
    }
    if let Some(i) = device {
        return named(&i).map(|d| sum(&[d])).into_iter().collect();
    }
    let mut own: Vec<_> = devs.iter().filter(|d| d.allowed(mode)).collect();
    own.sort_by_key(|d| std::cmp::Reverse(d.rank()));
    if own.is_empty() { Vec::new() } else { vec![sum(&own[..1]), sum(&own)] }
}

impl GpuEngine {
    /// The other cards with their own memory, the best first, for a model that does not fit on this one.
    pub fn other_cards(&self, mode: GpuLayersMode) -> Vec<usize> {
        let mut devs = list_gpu_devices_with_api(&self.api);
        devs.retain(|d| d.index != self.device.index && d.allowed(mode));
        devs.sort_by_key(|d| std::cmp::Reverse(d.rank()));
        devs.iter().map(|d| d.index).collect()
    }

    /// Joins cards that hold the layers of a model in this order. `None`: no card has any.
    pub fn join(cards: Vec<GpuEngine>) -> Option<GpuEngine> {
        let mut cards: Vec<GpuEngine> = cards.into_iter().filter(|c| !c.layers.is_empty()).collect();
        let all: usize = cards.iter().map(|c| c.layers.len()).sum();
        let mut end = all;
        let mut chain: Option<GpuEngine> = None;
        while let Some(mut c) = cards.pop() {
            end -= c.layers.len();
            (c.first_layer, c.whole) = (end, all == c.cfg.num_layers);
            if chain.is_some() {
                c.test_stop = 0;
            }
            c.next = chain.map(Box::new);
            chain = Some(c);
        }
        chain
    }

    fn chain(&self) -> impl Iterator<Item = &GpuEngine> {
        std::iter::successors(Some(self), |c| c.next.as_deref())
    }

    /// Names of all cards.
    pub fn names(&self) -> String {
        self.chain().map(|c| c.device.name.as_str()).collect::<Vec<_>>().join(" + ")
    }

    /// Bytes in use on all cards.
    pub fn vram_used(&self) -> usize {
        self.chain().map(|c| c.vram_used_bytes).sum()
    }

    /// Whether the card with the first layer has the table of words, so that it needs only their numbers.
    pub fn has_words(&self) -> bool {
        self.next.is_none() && self.lm_head.is_some()
    }

    /// Initializes an OpenCL GPU runtime for `cfg` + `rope` if a suitable GPU is present.
    /// Returns `Ok(None)` when `mode == CpuOnly`, no OpenCL driver exists, or `Auto` determines
    /// the GPU is integrated or slower than the CPU (so `auto` never regresses below CPU speed).
    pub fn try_init(
        cfg: &ModelConfig,
        rope: &RopeTables,
        rope_swa: Option<&RopeTables>,
        moe: Option<&MoeParams>,
        formats: &[GgmlType],
        mode: GpuLayersMode,
        preferred_device: Option<usize>,
        pool: &SubCorePool,
    ) -> Result<Option<Self>, String> {
        if matches!(mode, GpuLayersMode::CpuOnly | GpuLayersMode::Exact(0)) {
            return Ok(None);
        }
        let Some(api) = OpenClApi::load() else {
            return Ok(None);
        };
        let devs = list_gpu_devices_with_api(&api);
        if devs.is_empty() {
            return Ok(None);
        }

        let device = if let Some(idx) = preferred_device {
            match devs.get(idx) {
                Some(d) => d.clone(),
                None => return Err(format!("GPU device index {idx} out of range (found {})", devs.len())),
            }
        } else {
            // Auto-select best dedicated VRAM GPU; fall back to integrated only if user explicitly passed Exact(n) or All.
            let best_discrete = devs.iter().filter(|d| d.allowed(mode)).max_by_key(|d| d.rank());
            match best_discrete {
                Some(d) => d.clone(),
                None => match mode {
                    GpuLayersMode::Auto | GpuLayersMode::CpuOnly => {
                        if let Some(d) = devs.iter().find(|d| d.allowed(GpuLayersMode::All)) {
                            eprintln!(
                                "[BeeBit GPU] {} is not used by itself: BeeBit was not tested on cards of this maker yet. Try it with --gpu-layers all or the CPU/GPU button of the app.",
                                d.name
                            );
                        }
                        return Ok(None);
                    }
                    GpuLayersMode::All | GpuLayersMode::Exact(_) => devs
                        .iter()
                        .max_by_key(|d| d.vram_bytes.saturating_mul(d.compute_units as u64))
                        .unwrap()
                        .clone(),
                },
            }
        };

        if device.safe_vram_budget() == 0 {
            return Ok(None);
        }

        // Building the kernels takes seconds on some cards: only the formats of the file, and those of the head and the probe.
        let mut used = [false; N_KINDS];
        used[GpuMatKind::Q4.index()] = true;
        used[GpuMatKind::Q6.index()] = true;
        formats.iter().filter_map(|t| kind_of(*t)).for_each(|k| used[k.index()] = true);
        let (ctx, queue, program, kernels) = unsafe { init_opencl_context(&api, device.device_id, &attn_shapes(cfg), cfg.has_windows(), moe.is_some(), &used)? };

        // In Auto mode, only take the card when it is measurably faster (>= 1.15x) than this machine's CPU.
        // The number of its units says little: with the whole-number kernels a card with two writes twice as fast as a laptop CPU.
        if mode == GpuLayersMode::Auto {
            let (gpu_gbs, cpu_gbs) =
                benchmark_gpu_vs_cpu_probe(&api, ctx, queue, &kernels, pool, formats.contains(&GgmlType::I2S));
            if gpu_profile_enabled() {
                eprintln!("[GPU PROF] probe of {}: {gpu_gbs:.1} GB/s, processor {cpu_gbs:.1} GB/s", device.name);
            }
            if gpu_gbs < cpu_gbs * 1.15 {
                if gpu_gbs == 0.0 {
                    eprintln!("[BeeBit GPU] {} failed a short test (an error, no answer or wrong numbers) and is not used.", device.name);
                } else {
                    eprintln!(
                        "[BeeBit GPU] Auto-mode skipped {} (probe: GPU {:.1} GB/s vs CPU {:.1} GB/s; use --gpu-layers all to force VRAM offload).",
                        device.name, gpu_gbs, cpu_gbs
                    );
                }
                // Every call into the driver of a stopped card may hang: then all is left to the end of the process.
                if !api.stopped() {
                    unsafe {
                        kernels.release(&api);
                        let _ = (api.clReleaseProgram)(program);
                        let _ = (api.clReleaseCommandQueue)(queue);
                        let _ = (api.clReleaseContext)(ctx);
                    }
                }
                return Ok(None);
            }
        }

        let mut vram_used = 0usize;
        let rope_cos = alloc_copy_f32(&api, ctx, &rope.cos, &mut vram_used)?;
        let rope_sin = alloc_copy_f32(&api, ctx, &rope.sin, &mut vram_used)?;
        let rope_swa = match rope_swa {
            Some(r) => Some([alloc_copy_f32(&api, ctx, &r.cos, &mut vram_used)?, alloc_copy_f32(&api, ctx, &r.sin, &mut vram_used)?]),
            None => None,
        };

        let init_cap = device.batch_tokens();
        let d_pad = ((cfg.hidden_size + 255) / 256) * 256;
        let q_pad = ((cfg.q_dim + 255) / 256) * 256;
        let m_pad = ffn_width(cfg, moe);
        let buf_x = alloc_rw(&api, ctx, init_cap * cfg.hidden_size * 4, &mut vram_used)?;
        let buf_x_norm = alloc_rw(&api, ctx, init_cap * d_pad * 4, &mut vram_used)?;
        let buf_q = alloc_rw(&api, ctx, init_cap * cfg.q_dim * 4, &mut vram_used)?;
        let buf_k = alloc_rw(&api, ctx, init_cap * cfg.kv_dim * 4, &mut vram_used)?;
        let buf_v = alloc_rw(&api, ctx, init_cap * cfg.kv_dim * 4, &mut vram_used)?;
        let buf_attn = alloc_rw(&api, ctx, init_cap * q_pad * 4, &mut vram_used)?;
        let buf_gate = alloc_rw(&api, ctx, init_cap * m_pad * 4, &mut vram_used)?;
        let buf_up = alloc_rw(&api, ctx, init_cap * m_pad * 4, &mut vram_used)?;
        let buf_tok_ids = alloc_rw(&api, ctx, init_cap * 4, &mut vram_used)?;
        let buf_parts = alloc_rw(&api, ctx, FEW * ATTN_SEGS * (cfg.q_dim + 2 * cfg.num_heads) * 4, &mut vram_used)?;
        let gdn = match cfg.gdn {
            // SAFETY: the context and the device are alive.
            Some(g) => Some((g, unsafe { gdn_kernels(&api, ctx, device.device_id, g.d)? }, GdnBufs::new(&api, ctx, &g, init_cap, &mut vram_used)?)),
            None => None,
        };
        let buf_quant = alloc_quant(&api, ctx, init_cap, quant_width(cfg, m_pad), &mut vram_used)?;
        let moe = match moe {
            Some(p) => Some((p.clone(), MoeBufs::new(&api, ctx, p, cfg.hidden_size, init_cap, &mut vram_used)?)),
            None => None,
        };

        Ok(Some(Self {
            api,
            device,
            ctx,
            queue,
            program,
            kernels,
            cfg: cfg.clone(),
            is_norm_rope: rope.is_norm_rope,
            rope_cos,
            rope_sin,
            rope_swa,
            layers: Vec::new(),
            lm_head: None,
            batch_cap: init_cap,
            buf_x,
            buf_x_norm,
            buf_q,
            buf_k,
            buf_v,
            buf_attn,
            buf_gate,
            buf_up,
            buf_tok_ids,
            buf_parts,
            buf_quant,
            moe,
            gdn,
            host_scratch: RefCell::default(),
            vram_used_bytes: vram_used,
            pending: RefCell::default(),
            answers: RefCell::default(),
            rows: (0, Vec::new()),
            test_stop: std::env::var("BEEBIT_GPU_TEST_STOP").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
            first_layer: 0,
            whole: false,
            next: None,
        }))
    }

    /// Why the card stopped, if it did. Nothing it gave since then may be used.
    pub fn stop_reason(&self) -> Option<String> {
        match self.api.fault.load(Ordering::Relaxed) {
            0 => self.next.as_ref().and_then(|n| n.stop_reason()),
            NO_ANSWER => Some("no answer".to_string()),
            e => Some(format!("OpenCL error {e}")),
        }
    }

    /// Remembers tokens that go to the card at `start_pos`: if it stops, the processor reads them again.
    pub fn note_tokens(&mut self, tokens: &[u32], start_pos: usize) {
        let (first, rows) = &mut self.rows;
        if start_pos < *first {
            *first = start_pos;
        }
        rows.resize(start_pos - *first, 0);
        rows.extend_from_slice(tokens);
    }

    /// The tokens before `pos` whose keys and values are only on the card, and the position of the first.
    pub fn rows_only_here(&self, pos: usize) -> (usize, &[u32]) {
        let (first, ref rows) = self.rows;
        (first.min(pos), &rows[..pos.saturating_sub(first).min(rows.len())])
    }

    /// Waits until at most `left` commands are unfinished. `false`: the card has stopped.
    fn wait_until_left(&self, left: usize) -> bool {
        let mut pending = self.pending.borrow_mut();
        if self.api.stopped() {
            return false;
        }
        if pending.len() <= left {
            return true;
        }
        // SAFETY: the queue and the events are alive; an event is released once.
        unsafe {
            if !self.api.check((self.api.clFlush)(self.queue)) {
                return false;
            }
            let limit = if self.test_stop > 0 { Duration::from_secs(2) } else { NO_ANSWER_AFTER };
            while pending.len() > left {
                if !self.api.wait_event(pending[0].0, limit) {
                    return false;
                }
                pending.pop_front();
            }
        }
        true
    }

    /// Sends `data` to the card without waiting.
    fn write<T: Copy>(&self, mem: ClMem, data: &[T]) {
        self.write_at(mem, 0, data);
    }

    /// The same from byte `off` of the buffer on.
    fn write_at<T: Copy>(&self, mem: ClMem, off: usize, data: &[T]) {
        if self.api.stopped() {
            return;
        }
        let mut ev: ClEvent = ptr::null_mut();
        // SAFETY: `T` is a plain number; the copy lives in `pending` until the card has taken it.
        unsafe {
            let bytes = std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)).to_vec();
            let src = bytes.as_ptr() as *const c_void;
            let err = (self.api.clEnqueueWriteBuffer)(
                self.queue, mem, CL_FALSE, off, bytes.len(), src, 0, ptr::null(), &mut ev as *mut ClEvent as *mut c_void,
            );
            if self.api.check(err) {
                self.pending.borrow_mut().push_back((ev, bytes));
            }
        }
    }

    /// Waits for the card and copies `out.len()` numbers from the start of each part (buffer, first byte).
    fn read<T: Copy, const N: usize>(&self, parts: [(ClMem, usize); N], out: [&mut [T]; N]) -> bool {
        if self.api.stopped() {
            return false;
        }
        let mut answers = self.answers.borrow_mut();
        let need = out.iter().map(|o| std::mem::size_of_val(&**o)).sum::<usize>();
        if answers.len() < need {
            answers.resize(need, 0);
        }
        let mut at = 0;
        for ((mem, off), o) in parts.into_iter().zip(&out) {
            let n = std::mem::size_of_val(&**o);
            let mut ev: ClEvent = ptr::null_mut();
            // SAFETY: `answers` holds `need` bytes and does not move before the wait below.
            unsafe {
                let dst = answers.as_mut_ptr().add(at) as *mut c_void;
                let err = (self.api.clEnqueueReadBuffer)(
                    self.queue, mem, CL_FALSE, off, n, dst, 0, ptr::null(), &mut ev as *mut ClEvent as *mut c_void,
                );
                if !self.api.check(err) {
                    return false;
                }
            }
            self.pending.borrow_mut().push_back((ev, Vec::new()));
            at += n;
        }
        if !self.wait_until_left(0) {
            return false;
        }
        at = 0;
        for o in out {
            let n = std::mem::size_of_val(&*o);
            // SAFETY: the card has filled these bytes; both sides are plain numbers.
            unsafe { ptr::copy_nonoverlapping(answers.as_ptr().add(at), o.as_mut_ptr() as *mut u8, n) };
            at += n;
        }
        true
    }

    /// Before a new batch: no more than two of them wait in the queue.
    fn begin_batch(&mut self, b: usize) {
        self.ensure_batch_cap(b);
        self.wait_until_left(2 * (self.layers.len() + 1));
        if self.test_stop > 1 {
            self.test_stop -= 1;
        } else if self.test_stop == 1 {
            // SAFETY: a command that waits for an event nobody sets holds up all that follow it.
            unsafe {
                let never = (self.api.clCreateUserEvent)(self.ctx, ptr::null_mut());
                let _ = (self.api.clEnqueueMarkerWithWaitList)(self.queue, 1, &never, ptr::null_mut());
            }
        }
    }

    /// Lets `wait_until_left` see that a long batch goes forward.
    fn mark_layer(&self) {
        if self.api.stopped() {
            return;
        }
        let mut ev: ClEvent = ptr::null_mut();
        // SAFETY: the queue is alive.
        if self.api.check(unsafe { (self.api.clEnqueueMarkerWithWaitList)(self.queue, 0, ptr::null(), &mut ev) }) {
            self.pending.borrow_mut().push_back((ev, Vec::new()));
        }
    }

    /// Tokens of a prompt that are read at once.
    pub fn batch_tokens(&self) -> usize {
        self.chain().map(|c| c.device.batch_tokens()).min().unwrap_or(64)
    }

    /// Layers on all cards.
    pub fn num_layers(&self) -> usize {
        self.chain().map(|c| c.layers.len()).sum()
    }

    pub fn remaining_vram_budget(&self) -> usize {
        self.device.safe_vram_budget().saturating_sub(self.vram_used_bytes)
    }

    /// Uploads one transformer layer + allocates its GPU F16 KV-cache.
    /// Returns `Ok(true)` if uploaded, or `Ok(false)` if it wouldn't fit safely in remaining VRAM.
    /// `ffn`: gate, up and down; `None` for experts, which `upload_experts` or `host_experts` brings next.
    #[allow(clippy::too_many_arguments)]
    pub fn try_push_layer(
        &mut self,
        l: usize,
        gain: f32,
        attn_norm: &[f32],
        q_norm: Option<&[f32]>,
        k_norm: Option<&[f32]>,
        q_bias: Option<&[f32]>,
        k_bias: Option<&[f32]>,
        v_bias: Option<&[f32]>,
        attn_sub_norm: Option<&[f32]>,
        ffn_norm: &[f32],
        ffn_sub_norm: Option<&[f32]>,
        post_norms: [Option<&[f32]>; 2],
        attn_gate: Option<&TiledMatrix>,
        wq: &TiledMatrix,
        wk: &TiledMatrix,
        wv: &TiledMatrix,
        wo: &TiledMatrix,
        gdn: Option<&GdnLayer>,
        ffn: Option<[&TiledMatrix; 3]>,
    ) -> Result<bool, String> {
        let dims = *self.cfg.ld(l);
        let shape = head_shape(&self.cfg, &dims);
        let attn = attn_shapes(&self.cfg).iter().position(|s| *s == shape).unwrap_or(0);
        if gain != 1.0 && post_norms[1].is_none() {
            return Err("a factor on the layer without a norm before it".to_string());
        }
        let kv_values = self.cfg.max_seq_len * dims.kv_dim();
        // A Gated DeltaNet layer has one state instead of keys and values.
        let past_bytes = match self.cfg.gdn.filter(|_| gdn.is_some()) {
            Some(g) => [g.state_len() * 4, 0],
            None if self.cfg.kv_q8 => [kv_values + kv_values / KV_Q8_GROUP * 4; 2],
            None => [kv_values * 2; 2],
        };
        let wo = gdn.map_or(wo, |g| &g.w_out);
        let mats = || {
            let first = match gdn {
                Some(g) => [&g.w_qkv, &g.w_z, &g.w_alpha, &g.w_beta],
                None => [wq, wk, wv, wo],
            };
            first.into_iter().chain(gdn.map(|_| wo)).chain(attn_gate).chain(ffn.into_iter().flatten())
        };
        let weight_bytes: usize = mats().map(TiledMatrix::byte_len).sum();
        let norm_bytes = (attn_norm.len()
            + ffn_norm.len()
            + q_norm.map_or(0, |s| s.len())
            + k_norm.map_or(0, |s| s.len())
            + q_bias.map_or(0, |s| s.len())
            + k_bias.map_or(0, |s| s.len())
            + v_bias.map_or(0, |s| s.len())
            + attn_sub_norm.map_or(0, |s| s.len())
            + ffn_sub_norm.map_or(0, |s| s.len())
            + post_norms.iter().flatten().map(|s| s.len()).sum::<usize>()
            + gdn.map_or(0, |g| g.conv_w.len() + g.dt_bias.len() + g.a.len() + g.norm.len()))
            * 4;
        let need_total = weight_bytes + norm_bytes + past_bytes.iter().sum::<usize>();
        let max_alloc = self.device.max_alloc_bytes as usize;

        if need_total > self.remaining_vram_budget()
            || past_bytes[0] > max_alloc
            || mats().any(|m| m.byte_len() > max_alloc)
        {
            return Ok(false);
        }

        let mut used = 0usize;
        let g_attn_norm = alloc_copy_f32(&self.api, self.ctx, attn_norm, &mut used)?;
        let g_q_norm = match q_norm {
            Some(s) => Some(alloc_copy_f32(&self.api, self.ctx, s, &mut used)?),
            None => None,
        };
        let g_k_norm = match k_norm {
            Some(s) => Some(alloc_copy_f32(&self.api, self.ctx, s, &mut used)?),
            None => None,
        };
        let g_q_bias = match q_bias {
            Some(s) => Some(alloc_copy_f32(&self.api, self.ctx, s, &mut used)?),
            None => None,
        };
        let g_k_bias = match k_bias {
            Some(s) => Some(alloc_copy_f32(&self.api, self.ctx, s, &mut used)?),
            None => None,
        };
        let g_v_bias = match v_bias {
            Some(s) => Some(alloc_copy_f32(&self.api, self.ctx, s, &mut used)?),
            None => None,
        };
        let g_attn_sub = match attn_sub_norm {
            Some(s) => Some(alloc_copy_f32(&self.api, self.ctx, s, &mut used)?),
            None => None,
        };
        let g_ffn_norm = alloc_copy_f32(&self.api, self.ctx, ffn_norm, &mut used)?;
        let g_ffn_sub = match ffn_sub_norm {
            Some(s) => Some(alloc_copy_f32(&self.api, self.ctx, s, &mut used)?),
            None => None,
        };

        let [post_attn_norm, post_ffn_norm] = post_norms.map(|n| n.map(|s| alloc_copy_f32(&self.api, self.ctx, s, &mut used)));
        let attn_gate = attn_gate.map(|m| upload_tiled_matrix(&self.api, self.ctx, &self.kernels, m, &mut used)).transpose()?;

        let mixer = {
            let mut mat = |m: &TiledMatrix| upload_tiled_matrix(&self.api, self.ctx, &self.kernels, m, &mut used);
            match gdn {
                Some(g) => {
                    let mats = [mat(&g.w_qkv)?, mat(&g.w_z)?, mat(&g.w_alpha)?, mat(&g.w_beta)?];
                    let mut vec = |v: &[f32]| alloc_copy_f32(&self.api, self.ctx, v, &mut used);
                    let (conv_w, dt_bias, a, norm) = (vec(&g.conv_w)?, vec(&g.dt_bias)?, vec(&g.a)?, vec(&g.norm)?);
                    let state = alloc_rw(&self.api, self.ctx, past_bytes[0], &mut used)?;
                    GpuMixer::Gdn(Box::new(GpuGdn { mats, conv_w, dt_bias, a, norm, state }))
                }
                None => {
                    let (wq, wk, wv) = (mat(wq)?, mat(wk)?, mat(wv)?);
                    let kv_k = alloc_rw(&self.api, self.ctx, past_bytes[0], &mut used)?;
                    let kv_v = alloc_rw(&self.api, self.ctx, past_bytes[1], &mut used)?;
                    GpuMixer::Attention { wq, wk, wv, kv_k, kv_v }
                }
            }
        };
        let g_wo = upload_tiled_matrix(&self.api, self.ctx, &self.kernels, wo, &mut used)?;
        let g_ffn = match ffn {
            Some([gate, up, down]) => Some(GpuFfn::Dense([
                upload_tiled_matrix(&self.api, self.ctx, &self.kernels, gate, &mut used)?,
                upload_tiled_matrix(&self.api, self.ctx, &self.kernels, up, &mut used)?,
                upload_tiled_matrix(&self.api, self.ctx, &self.kernels, down, &mut used)?,
            ])),
            None => None,
        };

        self.vram_used_bytes += used;
        self.layers.push(GpuLayer {
            attn_norm: g_attn_norm,
            q_norm: g_q_norm,
            k_norm: g_k_norm,
            q_bias: g_q_bias,
            k_bias: g_k_bias,
            v_bias: g_v_bias,
            attn_sub_norm: g_attn_sub,
            ffn_norm: g_ffn_norm,
            ffn_sub_norm: g_ffn_sub,
            post_attn_norm: post_attn_norm.transpose()?,
            post_ffn_norm: post_ffn_norm.transpose()?,
            attn_gate,
            mixer,
            wo: g_wo,
            ffn: g_ffn,
            dims,
            attn,
            gain,
        });
        Ok(true)
    }

    /// Puts all experts of the last layer on the card.
    pub fn upload_experts(&mut self, src: &ExpertSource, pool: &SubCorePool) -> Result<(), String> {
        let (d, n) = (src.d, src.n_expert);
        let bpr = d.div_ceil(256);
        let mut router = vec![0f32; n.div_ceil(4) * bpr * 1024];
        for (e, row) in src.router.chunks_exact(d).enumerate() {
            for (c, part) in row.chunks(256).enumerate() {
                let at = ((e / 4) * bpr + c) * 1024 + (e % 4) * 256;
                router[at..at + part.len()].copy_from_slice(part);
            }
        }
        let mut used = 0usize;
        let mut bufs = vec![alloc_copy_f32(&self.api, self.ctx, &router, &mut used)?];
        let mut mats = Vec::new();
        for part in 0..3 {
            let mut up = || -> Result<GpuMatrix, String> {
                let first = src.matrix(part, 0).map_err(|e| e.to_string())?;
                let (rows, bpr) = (first.rows(), first.cols().div_ceil(256));
                let (kind, tile_stride, bytes) = tiles_for_gpu(&first)?;
                if self.kernels.gemm[kind.index()].is_null() {
                    return Err("no kernels were built for the format of the experts".to_string());
                }
                let len = bytes.len();
                if len * n > self.device.max_alloc_bytes as usize {
                    return Err("the experts are larger than one buffer of the card".to_string());
                }
                let mut all = vec![0u8; len * n];
                let parts: Vec<Mutex<(&mut [u8], Result<(), String>)>> =
                    all.chunks_exact_mut(len).map(|c| Mutex::new((c, Err("an expert was not read".to_string())))).collect();
                pool.parallel_for(n, |_tid, e| {
                    let mut g = parts[e].lock().unwrap_or_else(|p| p.into_inner());
                    let r = src.matrix(part, e).map_err(|e| e.to_string());
                    g.1 = r.and_then(|m| {
                        let (_, _, bytes) = tiles_for_gpu(&m)?;
                        if bytes.len() != len {
                            return Err("experts of different sizes".to_string());
                        }
                        g.0.copy_from_slice(&bytes);
                        Ok(())
                    });
                });
                for p in parts {
                    p.into_inner().unwrap_or_else(|p| p.into_inner()).1?;
                }
                let buf = alloc_copy_bytes(&self.api, self.ctx, &all, &mut used)?;
                Ok(GpuMatrix { kind, rows, bpr, tile_stride, buf })
            };
            match up() {
                Ok(m) => mats.push(m),
                Err(e) => {
                    bufs.extend(mats.into_iter().map(|m| m.buf));
                    // SAFETY: nothing on the card uses them yet.
                    bufs.iter().for_each(|b| unsafe { (self.api.clReleaseMemObject)(b.mem); });
                    return Err(e);
                }
            }
        }
        let mats: [GpuMatrix; 3] = mats.try_into().unwrap_or_else(|_| unreachable!());
        let shared = match src.shared {
            Some((ref m, ref score)) => {
                let mut mat = |m: &TiledMatrix| upload_tiled_matrix(&self.api, self.ctx, &self.kernels, m, &mut used);
                let m = [mat(&m[0])?, mat(&m[1])?, mat(&m[2])?];
                Some((m, score.as_ref().map(|s| alloc_copy_f32(&self.api, self.ctx, s, &mut used)).transpose()?))
            }
            None => None,
        };
        let gemma4 = match src.gemma4 {
            Some(ref g) => {
                let mut vec = |v: &[f32]| alloc_copy_f32(&self.api, self.ctx, v, &mut used);
                Some(GpuGemma4 {
                    router_norm: vec(&g.router_norm)?,
                    expert_norm: vec(&g.expert_norm)?,
                    shared_post: vec(&g.shared_post)?,
                    routed_post: vec(&g.routed_post)?,
                    expert_scale: vec(&g.expert_scale)?,
                })
            }
            None => None,
        };
        self.vram_used_bytes += used;
        let layer = self.layers.last_mut().expect("a layer was pushed before its experts");
        layer.ffn = Some(GpuFfn::Experts(GpuExperts { router: bufs.remove(0), mats, shared, gemma4 }));
        Ok(())
    }

    /// Leaves the experts of the last layer to the processor.
    pub fn host_experts(&mut self, moe: MoeFfn) {
        self.layers.last_mut().expect("a layer was pushed before its experts").ffn = Some(GpuFfn::Host(Box::new(moe)));
    }

    /// Layers with experts: those with the experts on the card, and all.
    pub fn expert_layers(&self) -> (usize, usize) {
        let layers = || self.chain().flat_map(|c| &c.layers);
        let card = layers().filter(|l| matches!(l.ffn, Some(GpuFfn::Experts(_)))).count();
        (card, card + layers().filter(|l| matches!(l.ffn, Some(GpuFfn::Host(_)))).count())
    }

    /// Uploads `lm_head` (`RowMatrixQ8`: native `Q8_0` or `Q6_K`) + `output_norm` to GPU for exact
    /// full-vocabulary GPU argmax (zero approximation, zero CPU `FastLmHead` RAM!) if it fits in VRAM.
    pub fn try_upload_lm_head(
        &mut self,
        head: &RowMatrixQ8,
        output_norm: &[f32],
    ) -> Result<bool, String> {
        if let Some(ref mut n) = self.next {
            return n.try_upload_lm_head(head, output_norm);
        }
        let n_groups = 512usize;
        let tile = std::mem::size_of::<Tile4x256Q6>();
        let (tile_rows, bpr) = (head.rows.div_ceil(4), head.cols.div_ceil(256));
        let w_bytes = match head.fmt {
            RowFormat::Q8_0 => head.data.len(),
            RowFormat::Q6K => tile_rows * bpr * tile,
        };
        let need = w_bytes + output_norm.len() * 4 + n_groups * 8 + head.rows * 4;
        if need > self.remaining_vram_budget() || w_bytes > self.device.max_alloc_bytes as usize {
            return Ok(false);
        }
        let mut used = 0usize;
        let weights = match head.fmt {
            RowFormat::Q8_0 => HeadWeights::Rows(alloc_copy_bytes(&self.api, self.ctx, head.data.as_slice(), &mut used)?),
            RowFormat::Q6K => {
                let buf = alloc_rw(&self.api, self.ctx, w_bytes, &mut used)?;
                let row = bpr * tile;
                let mut part = vec![0u8; tile_rows.min(4096) * row];
                for at in (0..tile_rows).step_by(4096) {
                    let n = (tile_rows - at).min(4096);
                    std::thread::scope(|s| {
                        for (c, out) in part[..n * row].chunks_mut(1024 * row).enumerate() {
                            s.spawn(move || {
                                for (i, o) in out.chunks_exact_mut(tile).enumerate() {
                                    q6_tile_for_gpu(head, (at + c * 1024 + i / bpr) * 4, i % bpr, o);
                                }
                            });
                        }
                    });
                    // SAFETY: the call blocks, so `part` can be filled again after it.
                    let err = unsafe {
                        (self.api.clEnqueueWriteBuffer)(
                            self.queue,
                            buf.mem,
                            CL_TRUE,
                            at * row,
                            n * row,
                            part.as_ptr() as *const c_void,
                            0,
                            ptr::null(),
                            ptr::null_mut(),
                        )
                    };
                    if err != CL_SUCCESS {
                        // SAFETY: nothing else holds the buffer yet.
                        unsafe { (self.api.clReleaseMemObject)(buf.mem) };
                        return Err(format!("writing the head to the card failed: {err}"));
                    }
                }
                HeadWeights::Tiles(GpuMatrix { kind: GpuMatKind::Q6, rows: head.rows, bpr, tile_stride: tile, buf })
            }
        };
        let g_norm = alloc_copy_f32(&self.api, self.ctx, output_norm, &mut used)?;
        let logits = alloc_rw(&self.api, self.ctx, FEW * head.rows * 4, &mut used)?;
        let partial_ids = alloc_rw(&self.api, self.ctx, FEW * n_groups * 4, &mut used)?;
        let partial_vals = alloc_rw(&self.api, self.ctx, FEW * n_groups * 4, &mut used)?;
        self.vram_used_bytes += used;
        self.lm_head = Some(GpuLmHead {
            vocab_size: head.rows,
            row_bytes: head.row_bytes,
            weights,
            output_norm: g_norm,
            logits,
            partial_ids,
            partial_vals,
            n_groups,
        });
        Ok(true)
    }

    fn ensure_batch_cap(&mut self, b: usize) {
        if b <= self.batch_cap || !self.wait_until_left(0) {
            return;
        }
        unsafe {
            let rel = |m: ClMem| {
                let _ = (self.api.clReleaseMemObject)(m);
            };
            let old = self.buf_x.bytes
                + self.buf_x_norm.bytes
                + self.buf_q.bytes
                + self.buf_k.bytes
                + self.buf_v.bytes
                + self.buf_attn.bytes
                + self.buf_gate.bytes
                + self.buf_up.bytes
                + self.buf_tok_ids.bytes
                + self.buf_quant.iter().map(|b| b.bytes).sum::<usize>()
                + self.moe.iter().flat_map(|m| m.1.all()).map(|b| b.bytes).sum::<usize>()
                + self.gdn.iter().flat_map(|g| g.2.all()).map(|b| b.bytes).sum::<usize>();
            self.vram_used_bytes = self.vram_used_bytes.saturating_sub(old);
            rel(self.buf_x.mem);
            rel(self.buf_x_norm.mem);
            rel(self.buf_q.mem);
            rel(self.buf_k.mem);
            rel(self.buf_v.mem);
            rel(self.buf_attn.mem);
            rel(self.buf_gate.mem);
            rel(self.buf_up.mem);
            rel(self.buf_tok_ids.mem);
            self.buf_quant.iter().for_each(|b| rel(b.mem));
            self.moe.iter().flat_map(|m| m.1.all()).for_each(|b| rel(b.mem));
            self.gdn.iter().flat_map(|g| g.2.all()).for_each(|b| rel(b.mem));
        }
        let mut used = 0usize;
        let d_pad = ((self.cfg.hidden_size + 255) / 256) * 256;
        let q_pad = ((self.cfg.q_dim + 255) / 256) * 256;
        let m_pad = ffn_width(&self.cfg, self.moe.as_ref().map(|m| &m.0));
        self.buf_x = alloc_rw(&self.api, self.ctx, b * self.cfg.hidden_size * 4, &mut used).expect("GPU buf_x alloc");
        self.buf_x_norm = alloc_rw(&self.api, self.ctx, b * d_pad * 4, &mut used).expect("GPU buf_x_norm alloc");
        self.buf_q = alloc_rw(&self.api, self.ctx, b * self.cfg.q_dim * 4, &mut used).expect("GPU buf_q alloc");
        self.buf_k = alloc_rw(&self.api, self.ctx, b * self.cfg.kv_dim * 4, &mut used).expect("GPU buf_k alloc");
        self.buf_v = alloc_rw(&self.api, self.ctx, b * self.cfg.kv_dim * 4, &mut used).expect("GPU buf_v alloc");
        self.buf_attn = alloc_rw(&self.api, self.ctx, b * q_pad * 4, &mut used).expect("GPU buf_attn alloc");
        self.buf_gate = alloc_rw(&self.api, self.ctx, b * m_pad * 4, &mut used).expect("GPU buf_gate alloc");
        self.buf_up = alloc_rw(&self.api, self.ctx, b * m_pad * 4, &mut used).expect("GPU buf_up alloc");
        self.buf_tok_ids = alloc_rw(&self.api, self.ctx, b * 4, &mut used).expect("GPU buf_tok_ids alloc");
        self.buf_quant = alloc_quant(&self.api, self.ctx, b, quant_width(&self.cfg, m_pad), &mut used).expect("GPU buf_quant alloc");
        if let Some((ref p, ref mut bufs)) = self.moe {
            *bufs = MoeBufs::new(&self.api, self.ctx, p, self.cfg.hidden_size, b, &mut used).expect("GPU expert buffers alloc");
        }
        if let Some((ref g, _, ref mut bufs)) = self.gdn {
            *bufs = GdnBufs::new(&self.api, self.ctx, g, b, &mut used).expect("GPU Gated DeltaNet buffers alloc");
        }
        self.vram_used_bytes += used;
        self.batch_cap = b;
    }

    /// Layers with keys and values: place in the model, values of a token, buffer of the keys, buffer of the values.
    fn kv_layers(&self) -> impl Iterator<Item = (usize, usize, ClMem, ClMem)> + '_ {
        self.layers.iter().enumerate().filter_map(|(l, gl)| match gl.mixer {
            GpuMixer::Attention { ref kv_k, ref kv_v, .. } => Some((self.first_layer + l, gl.dims.kv_dim(), kv_k.mem, kv_v.mem)),
            GpuMixer::Gdn(_) => None,
        })
    }

    /// Copies the recurrent state of the layers on the cards to `kv`, or back when `load`. `false`: a card has stopped.
    pub fn copy_recurrent(&self, kv: &mut KvCache, load: bool) -> bool {
        self.chain().all(|c| {
            c.layers.iter().enumerate().all(|(l, gl)| {
                let (GpuMixer::Gdn(g), Some((dims, ..))) = (&gl.mixer, &c.gdn) else { return true };
                let state = kv.recurrent_state(c.first_layer + l, dims.state_len());
                if load {
                    c.write(g.state.mem, state);
                    return c.wait_until_left(0);
                }
                c.read([(g.state.mem, 0)], [state])
            })
        })
    }

    /// Synchronizes cached KV prefix `[0 .. matched_tokens]` from CPU `KvCache` -> GPU VRAM
    /// (enables SSD Radix KV-Cache hits on GPU with 1 async burst!).
    pub fn upload_kv_prefix(&mut self, kv: &KvCache, matched_tokens: usize) {
        if matched_tokens == 0 {
            return;
        }
        // The GPU keeps `[pos][kv_dim]` rows.
        let n = matched_tokens * self.cfg.kv_dim;
        if self.cfg.kv_q8 {
            let (mut kb, mut vb) = (vec![0i8; n], vec![0i8; n]);
            let (mut ks, mut vs) = (vec![0f32; n / KV_Q8_GROUP], vec![0f32; n / KV_Q8_GROUP]);
            for (l, kv_dim, kv_k, kv_v) in self.kv_layers() {
                let n = matched_tokens * kv_dim;
                let s = n / KV_Q8_GROUP;
                kv.read_rows_q8(l, 0, [(&mut kb[..n], &mut ks[..s]), (&mut vb[..n], &mut vs[..s])]);
                for (mem, bytes, scales) in [(kv_k, &kb, &ks), (kv_v, &vb, &vs)] {
                    self.write(mem, &bytes[..n]);
                    self.write_at(mem, self.cfg.max_seq_len * kv_dim, &scales[..s]);
                }
                self.wait_until_left(0);
            }
        } else {
            let (mut k_rows, mut v_rows) = (vec![0u16; n], vec![0u16; n]);
            for (l, kv_dim, kv_k, kv_v) in self.kv_layers() {
                let n = matched_tokens * kv_dim;
                kv.read_rows_f16(l, 0, &mut k_rows[..n], &mut v_rows[..n]);
                self.write(kv_k, &k_rows[..n]);
                self.write(kv_v, &v_rows[..n]);
                self.wait_until_left(0);
            }
        }
        self.rows = (matched_tokens, Vec::new());
        if let Some(ref mut n) = self.next {
            n.upload_kv_prefix(kv, matched_tokens);
        }
    }

    /// Downloads newly computed KV prefix `[start_pos .. end_pos]` from GPU VRAM -> CPU `KvCache`
    /// so `RadixKvCache::store_prefix` can persist GPU-prefilled blocks to the single-file SSD arena!
    /// `false`: the card has stopped and `kv` did not get them.
    pub fn download_kv_range(&mut self, kv: &mut KvCache, start_pos: usize, end_pos: usize) -> bool {
        if end_pos <= start_pos {
            return self.stop_reason().is_none();
        }
        if self.next.as_mut().is_some_and(|n| !n.download_kv_range(kv, start_pos, end_pos)) {
            return false;
        }
        let n = (end_pos - start_pos) * self.cfg.kv_dim;
        if self.cfg.kv_q8 {
            let (mut kb, mut vb) = (vec![0i8; n], vec![0i8; n]);
            let (mut ks, mut vs) = (vec![0f32; n / KV_Q8_GROUP], vec![0f32; n / KV_Q8_GROUP]);
            for (l, kv_dim, kv_k, kv_v) in self.kv_layers() {
                let (off, n) = (start_pos * kv_dim, (end_pos - start_pos) * kv_dim);
                let (at, s) = (self.cfg.max_seq_len * kv_dim + off / KV_Q8_GROUP * 4, n / KV_Q8_GROUP);
                if !self.read([(kv_k, off), (kv_v, off)], [&mut kb[..n], &mut vb[..n]]) || !self.read([(kv_k, at), (kv_v, at)], [&mut ks[..s], &mut vs[..s]]) {
                    return false;
                }
                kv.write_rows_q8(l, start_pos, [(&kb[..n], &ks[..s]), (&vb[..n], &vs[..s])]);
            }
        } else {
            let (mut k_rows, mut v_rows) = (vec![0u16; n], vec![0u16; n]);
            for (l, kv_dim, kv_k, kv_v) in self.kv_layers() {
                let (off, n) = (start_pos * kv_dim, (end_pos - start_pos) * kv_dim);
                if !self.read([(kv_k, off * 2), (kv_v, off * 2)], [&mut k_rows[..n], &mut v_rows[..n]]) {
                    return false;
                }
                kv.write_rows_f16(l, start_pos, &k_rows[..n], &v_rows[..n]);
            }
        }
        let (first, rows) = &mut self.rows;
        if start_pos <= *first && end_pos > *first {
            rows.drain(..(end_pos - *first).min(rows.len()));
            *first = end_pos;
        }
        true
    }

    /// Runs `B` tokens (`xs_host`: length `B * d`) through the layers of all cards. While a card works on this batch,
    /// the one before it can already take the next.
    /// If `readback_x == true`, reads final hidden states back into `xs_host` (for hybrid CPU tail).
    pub fn forward_layers_batch(
        &mut self,
        xs_host: &mut [f32],
        b: usize,
        start_pos: usize,
        readback_x: bool,
        pool: &SubCorePool,
    ) {
        self.begin_batch(b);
        let xs = &mut xs_host[..b * self.cfg.hidden_size];
        self.write(self.buf_x.mem, xs);
        self.run_all_layers(b, start_pos, pool);
        if (readback_x || self.next.is_some()) && !self.read([(self.buf_x.mem, 0)], [&mut *xs]) {
            return;
        }
        if let Some(ref mut n) = self.next {
            n.forward_layers_batch(xs, b, start_pos, readback_x, pool);
        }
    }

    /// Zero-PCIe-upload hidden-only prefill (populates GPU KV-cache without evaluating `lm_head`).
    pub fn forward_tied_gpu_hidden_only(&mut self, tokens: &[u32], start_pos: usize, pool: &SubCorePool) {
        let b = tokens.len();
        self.begin_batch(b);
        self.write(self.buf_tok_ids.mem, tokens);
        self.enqueue_embed_lookup(b);
        self.run_all_layers(b, start_pos, pool);
    }

    /// Zero-PCIe-upload fast path when `token_embd` is tied to GPU `lm_head`:
    /// looks up embeddings directly on GPU, runs ALL GPU layers, then computes exact GPU argmax
    /// for `tokens[eval_idx]` (`eval_idx` = `b - 1` for prefill/single-token)!
    pub fn forward_tied_gpu_argmax(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        eval_idx: usize,
        pool: &SubCorePool,
    ) -> (u32, f32) {
        let b = tokens.len();
        self.begin_batch(b);
        self.write(self.buf_tok_ids.mem, tokens);
        self.enqueue_embed_lookup(b);
        self.run_all_layers(b, start_pos, pool);
        self.gpu_argmax_at(eval_idx)
    }

    /// Whether a step over up to `FEW` tokens gives every one of them the same bits as a step of its own: all kernels in use
    /// must have the variant for a few tokens, which only cards with whole-number products have.
    pub fn few_like_one(&self) -> bool {
        let Some(dot) = &self.kernels.dot else { return false };
        let whole = |m: &GpuMatrix| !dot.few[m.kind.index()][0].is_null();
        let head = |h: &GpuLmHead| match &h.weights {
            HeadWeights::Rows(_) => true,
            HeadWeights::Tiles(m) => whole(m),
        };
        self.kernels.attn.iter().all(|a| !a.attn_one.is_null())
            && self.gdn.is_none()
            && self.next.as_ref().map_or(self.lm_head.as_ref().is_some_and(head), |n| n.few_like_one())
            && self.layers.iter().all(|l| {
                let GpuMixer::Attention { wq, wk, wv, .. } = &l.mixer else { return false };
                [wq, wk, wv, &l.wo].into_iter().chain(&l.attn_gate).all(whole)
                    && match &l.ffn {
                        Some(GpuFfn::Dense(m)) => m.iter().all(whole),
                        Some(GpuFfn::Experts(e)) => {
                            e.mats.iter().all(|m| !dot.expert[m.kind.index()][0].is_null()) && e.shared.iter().flat_map(|s| &s.0).all(whole)
                        }
                        _ => true,
                    }
            })
    }

    /// The scores of the whole vocabulary after token `tok_idx`, which is already in `self.buf_x`.
    pub fn read_logits_at(&self, tok_idx: usize, logits: &mut Vec<f32>) {
        self.enqueue_logits(tok_idx, 1);
        self.read_logits_row(0, logits);
    }

    /// The scores that `enqueue_logits` made for its token `row`.
    pub fn read_logits_row(&self, row: usize, logits: &mut Vec<f32>) {
        if let Some(ref n) = self.next {
            return n.read_logits_row(row, logits);
        }
        let head = self.lm_head.as_ref().expect("GPU lm_head not uploaded");
        logits.resize(head.vocab_size, 0.0);
        self.read([(head.logits.mem, row * head.vocab_size * 4)], [&mut logits[..]]);
    }

    /// `output_norm` and the head for `b` tokens of `buf_x`, `FEW` at most, into the rows of `head.logits`.
    pub fn enqueue_logits(&self, tok_idx: usize, b: usize) {
        if let Some(ref n) = self.next {
            return n.enqueue_logits(tok_idx, b);
        }
        assert!(b <= FEW);
        let head = self.lm_head.as_ref().expect("GPU lm_head not uploaded");
        let d = self.cfg.hidden_size;
        let eps = self.cfg.rms_eps;
        let x_off = (tok_idx * d) as u32;
        let zero_off = 0u32;
        let d_pad = d.div_ceil(256) * 256;
        unsafe {
            let k = self.kernels.rmsnorm;
            set_arg(&self.api, k, 0, &self.buf_x.mem);
            set_arg(&self.api, k, 1, &head.output_norm.mem);
            set_arg(&self.api, k, 2, &self.buf_x_norm.mem);
            set_arg(&self.api, k, 3, &(d as u32));
            set_arg(&self.api, k, 4, &eps);
            set_arg(&self.api, k, 5, &x_off);
            set_arg(&self.api, k, 6, &zero_off);
            set_arg(&self.api, k, 7, &(d as u32));
            set_arg(&self.api, k, 8, &(d_pad as u32));
            set_arg(&self.api, k, 9, &0u32);
            let wg = 128usize.min(self.device.max_wg_size);
            enqueue_2d(&self.api, self.queue, k, wg, b, wg, 1);

            match &head.weights {
                HeadWeights::Tiles(m) => self.enqueue_mats(&self.buf_x_norm, b, &[(m, &head.logits, 0, head.vocab_size)]),
                HeadWeights::Rows(w) => {
                    let k = self.kernels.logits_q8;
                    set_arg(&self.api, k, 0, &w.mem);
                    set_arg(&self.api, k, 1, &self.buf_x_norm.mem);
                    set_arg(&self.api, k, 2, &head.logits.mem);
                    set_arg(&self.api, k, 3, &(head.vocab_size as u32));
                    set_arg(&self.api, k, 4, &(d as u32));
                    set_arg(&self.api, k, 5, &(head.row_bytes as u32));
                    let smem_bytes = if d <= 4096 { d * 4 } else { 4 };
                    let _ = (self.api.clSetKernelArg)(k, 6, smem_bytes, ptr::null());
                    for tok in 0..b {
                        set_arg(&self.api, k, 7, &((tok * d_pad) as u32));
                        set_arg(&self.api, k, 8, &((tok * head.vocab_size) as u32));
                        // 16 rows in a group, 8 threads for a row
                        enqueue_1d(&self.api, self.queue, k, head.n_groups * 128, 128);
                    }
                }
            }
        }
    }

    /// The best next word after token `tok_idx`, which is already in `self.buf_x`, and its score.
    pub fn gpu_argmax_at(&self, tok_idx: usize) -> (u32, f32) {
        self.gpu_argmax_few(tok_idx, 1)[0]
    }

    /// The same for `b` tokens from `tok_idx` on, `FEW` at most.
    pub fn gpu_argmax_few(&self, tok_idx: usize, b: usize) -> Vec<(u32, f32)> {
        if let Some(ref n) = self.next {
            return n.gpu_argmax_few(tok_idx, b);
        }
        self.enqueue_logits(tok_idx, b);
        let head = self.lm_head.as_ref().expect("GPU lm_head not uploaded");
        let (ak, n) = (self.kernels.argmax, head.n_groups);
        // SAFETY: the buffers hold `FEW` rows.
        unsafe {
            set_arg(&self.api, ak, 0, &head.logits.mem);
            set_arg(&self.api, ak, 1, &head.partial_ids.mem);
            set_arg(&self.api, ak, 2, &head.partial_vals.mem);
            set_arg(&self.api, ak, 3, &(head.vocab_size as u32));
            enqueue_2d(&self.api, self.queue, ak, n * 32, b, 32, 1);
        }
        let t0 = gpu_profile_enabled().then(Instant::now);
        // Only the best of every group comes back. Words and scores have the same size.
        let (mut ids, mut bits) = (vec![0u32; n * b], vec![0u32; n * b]);
        self.read([(head.partial_ids.mem, 0), (head.partial_vals.mem, 0)], [&mut ids[..], &mut bits[..]]);
        if let Some(t0) = t0 {
            eprintln!("[GPU PROF] lm_head_argmax (vocab={}, d={}): {:.2} ms", head.vocab_size, self.cfg.hidden_size, t0.elapsed().as_secs_f64() * 1000.0);
        }
        let best = |(ids, bits): (&[u32], &[u32])| {
            ids.iter().zip(bits).fold((0, f32::NEG_INFINITY), |best, (&id, &v)| if f32::from_bits(v) > best.1 { (id, f32::from_bits(v)) } else { best })
        };
        ids.chunks(n).zip(bits.chunks(n)).map(best).collect()
    }

    fn enqueue_embed_lookup(&self, b: usize) {
        let head = self.lm_head.as_ref().expect("tied GPU embed requires lm_head");
        let d = self.cfg.hidden_size;
        unsafe {
            // Bytes of a row, or tiles in a row.
            let (k, width) = match &head.weights {
                HeadWeights::Rows(_) => (self.kernels.embed_q8, head.row_bytes),
                HeadWeights::Tiles(m) => (self.kernels.embed_q6, m.bpr),
            };
            set_arg(&self.api, k, 0, &head.weights.mem());
            set_arg(&self.api, k, 1, &self.buf_tok_ids.mem);
            set_arg(&self.api, k, 2, &self.buf_x.mem);
            set_arg(&self.api, k, 3, &(d as u32));
            set_arg(&self.api, k, 4, &(width as u32));
            set_arg(&self.api, k, 5, &(b as u32));
            let wg = 128usize;
            let total = b * d;
            let global = ((total + wg - 1) / wg) * wg;
            enqueue_1d(&self.api, self.queue, k, global, wg);
        }
    }

    fn run_all_layers(&self, b: usize, start_pos: usize, pool: &SubCorePool) {
        let mut host = self.layers.iter().filter_map(|l| match l.ffn {
            Some(GpuFfn::Host(ref m)) => Some(m.reads_disk()),
            _ => None,
        });
        match host.next() {
            // With layers on the processor after these, the engine counts the time of both together.
            Some(disk) if self.whole => pool.step(b, disk, || self.enqueue_all_layers(b, start_pos, pool)),
            _ => self.enqueue_all_layers(b, start_pos, pool),
        }
    }

    fn enqueue_all_layers(&self, b: usize, start_pos: usize, pool: &SubCorePool) {
        let d = self.cfg.hidden_size;
        let d_pad = ((d + 255) / 256) * 256;
        let eps = self.cfg.rms_eps;
        let act = self.act_kind();
        let is_norm_rope = if self.is_norm_rope { 1u32 } else { 0u32 };
        let wg_norm = 128usize.min(self.device.max_wg_size);

        let prof = gpu_profile_enabled();
        let (mut t_norm, mut t_qkv, mut t_rope, mut t_attn, mut t_wo, mut t_gu, mut t_act, mut t_dn) =
            (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut t_moe, mut t_host, mut t_gdn) = ([0.0f64; 4], 0.0f64, 0.0f64);
        let sync_t = |q: ClCommandQueue, api: &OpenClApi| {
            if prof {
                unsafe { let _ = (api.clFinish)(q); }
            }
        };

        for (l, layer) in self.layers.iter().enumerate() {
            let swa = self.cfg.is_swa_layer(self.first_layer + l);
            let window = if swa { self.cfg.swa_window } else { NO_WINDOW };
            let LayerDims { num_heads: heads, num_kv_heads: kv_heads, head_dim: hd, ffn: m, .. } = layer.dims;
            let (q_dim, kv_dim) = (heads * hd, kv_heads * hd);
            let (q_pad, m_pad) = (q_dim.next_multiple_of(256), m.next_multiple_of(256));
            let shape = AttnShape { heads, hd, kv_dim, scale: self.cfg.attn_scale, window, out_stride: q_pad };
            let (rope_cos, rope_sin, n_rot) = match self.rope_swa {
                Some([ref c, ref s]) if swa => (c, s, self.cfg.rope_n_rot_swa),
                _ => (&self.rope_cos, &self.rope_sin, self.cfg.rope_n_rot),
            };
            // SAFETY: the buffers hold `b` tokens, see `ensure_batch_cap`.
            unsafe {
                // 1. Attention RMSNorm: buf_x (stride d) -> buf_x_norm (stride d_pad, zero-padded)
                let ts = std::time::Instant::now();
                self.enqueue_rmsnorm(&self.buf_x, &layer.attn_norm, &self.buf_x_norm, d, d, d_pad, eps, b, wg_norm);
                sync_t(self.queue, &self.api);
                if prof { t_norm += ts.elapsed().as_secs_f64() * 1000.0; }

                'mix: {
                    let (wq, wk, wv, kv_k, kv_v) = match layer.mixer {
                        GpuMixer::Attention { ref wq, ref wk, ref wv, ref kv_k, ref kv_v } => (wq, wk, wv, kv_k, kv_v),
                        GpuMixer::Gdn(ref g) => {
                            let ts = std::time::Instant::now();
                            self.enqueue_gdn(g, &layer.wo, b, start_pos == 0);
                            sync_t(self.queue, &self.api);
                            if prof { t_gdn += ts.elapsed().as_secs_f64() * 1000.0; }
                            break 'mix;
                        }
                    };

                    // 2. Q, K, V projections
                    let ts = std::time::Instant::now();
                    let qkv = [(wq, &self.buf_q, 0, q_dim), (wk, &self.buf_k, 0, kv_dim), (wv, &self.buf_v, 0, kv_dim)];
                    match layer.attn_gate {
                        Some(ref g) => self.enqueue_mats(&self.buf_x_norm, b, &[qkv[0], qkv[1], qkv[2], (g, &self.buf_gate, 0, q_pad)]),
                        None => self.enqueue_mats(&self.buf_x_norm, b, &qkv),
                    }
                    sync_t(self.queue, &self.api);
                    if prof { t_qkv += ts.elapsed().as_secs_f64() * 1000.0; }

                    // 3. Optional QKV Bias + QK-Norm + RoPE + F16 KV-Cache write
                    let ts = std::time::Instant::now();
                    let qn_mem = layer.q_norm.as_ref().map_or(layer.attn_norm.mem, |x| x.mem);
                    let kn_mem = layer.k_norm.as_ref().map_or(layer.attn_norm.mem, |x| x.mem);
                    let qb_mem = layer.q_bias.as_ref().map_or(layer.attn_norm.mem, |x| x.mem);
                    let kb_mem = layer.k_bias.as_ref().map_or(layer.attn_norm.mem, |x| x.mem);
                    let vb_mem = layer.v_bias.as_ref().map_or(layer.attn_norm.mem, |x| x.mem);
                    let has_qn: u32 = u32::from(layer.q_norm.is_some());
                    let has_kn: u32 = u32::from(layer.k_norm.is_some());
                    let has_qb: u32 = u32::from(layer.q_bias.is_some());
                    let has_kb: u32 = u32::from(layer.k_bias.is_some());
                    let has_vb: u32 = u32::from(layer.v_bias.is_some());
                    let ak = &self.kernels.attn[layer.attn];
                    let kr = ak.qk_rope_kv;
                    set_arg(&self.api, kr, 0, &self.buf_q.mem);
                    set_arg(&self.api, kr, 1, &self.buf_k.mem);
                    set_arg(&self.api, kr, 2, &self.buf_v.mem);
                    set_arg(&self.api, kr, 3, &qn_mem);
                    set_arg(&self.api, kr, 4, &kn_mem);
                    set_arg(&self.api, kr, 5, &qb_mem);
                    set_arg(&self.api, kr, 6, &kb_mem);
                    set_arg(&self.api, kr, 7, &vb_mem);
                    set_arg(&self.api, kr, 8, &rope_cos.mem);
                    set_arg(&self.api, kr, 9, &rope_sin.mem);
                    set_arg(&self.api, kr, 10, &kv_k.mem);
                    set_arg(&self.api, kr, 11, &kv_v.mem);
                    set_arg(&self.api, kr, 12, &(heads as u32));
                    set_arg(&self.api, kr, 13, &(kv_heads as u32));
                    set_arg(&self.api, kr, 14, &(hd as u32));
                    set_arg(&self.api, kr, 15, &(start_pos as u32));
                    set_arg(&self.api, kr, 16, &(b as u32));
                    set_arg(&self.api, kr, 17, &eps);
                    set_arg(&self.api, kr, 18, &has_qn);
                    set_arg(&self.api, kr, 19, &has_kn);
                    set_arg(&self.api, kr, 20, &has_qb);
                    set_arg(&self.api, kr, 21, &has_kb);
                    set_arg(&self.api, kr, 22, &has_vb);
                    set_arg(&self.api, kr, 23, &is_norm_rope);
                    set_arg(&self.api, kr, 24, &(n_rot as u32));
                    set_arg(&self.api, kr, 25, &self.cfg.attn_temp_scale);
                    set_arg(&self.api, kr, 26, &(self.cfg.attn_temp_floor as u32));
                    set_arg(&self.api, kr, 27, &u32::from(self.cfg.v_norm));
                    let total_heads = heads + kv_heads;
                    let wg_r = hd.min(256);
                    enqueue_2d(&self.api, self.queue, kr, total_heads * wg_r, b, wg_r, 1);
                    sync_t(self.queue, &self.api);
                    if prof { t_rope += ts.elapsed().as_secs_f64() * 1000.0; }

                    // 4. Online Flash GQA Attention (directly over GPU F16 KV-Cache!)
                    let ts = std::time::Instant::now();
                    let many = b > 1 && !ak.attn_batch.is_null();
                    // Small steps have the same bits as one by one, where the matrices have them too. The other kernels take
                    // no head over 256.
                    let one = (b == 1 || hd > 256 || (b <= FEW && self.kernels.dot.is_some())) && !ak.attn_one.is_null();
                    if one {
                        let bufs = [&self.buf_q, kv_k, kv_v, &self.buf_parts, &self.buf_attn];
                        enqueue_attn_one(&self.api, self.queue, ak, bufs, &shape, start_pos + 1, b);
                    } else {
                        let bufs = [&self.buf_q, kv_k, kv_v, &self.buf_attn];
                        let f = if many { enqueue_attn_batch } else { enqueue_attn_plain };
                        f(&self.api, self.queue, ak, bufs, &shape, start_pos, b);
                    }
                    if layer.attn_gate.is_some() {
                        self.enqueue_act(&self.buf_attn, &self.buf_gate, q_dim, q_pad, b, 2);
                    }
                    sync_t(self.queue, &self.api);
                    if prof { t_attn += ts.elapsed().as_secs_f64() * 1000.0; }

                    // 5. Optional BitNet `attn_sub_norm` in-place + W_o fused with residual add onto `buf_x`!
                    let ts = std::time::Instant::now();
                    if let Some(ref asn) = layer.attn_sub_norm {
                        self.enqueue_rmsnorm(&self.buf_attn, asn, &self.buf_attn, q_dim, q_pad, q_pad, eps, b, wg_norm);
                    }
                    self.enqueue_result(&self.buf_attn, b, &layer.wo, layer.post_attn_norm.as_ref(), 1.0);
                    sync_t(self.queue, &self.api);
                    if prof { t_wo += ts.elapsed().as_secs_f64() * 1000.0; }
                }

                // 6. FFN RMSNorm: buf_x -> buf_x_norm (padded stride d_pad)
                let ts = std::time::Instant::now();
                self.enqueue_rmsnorm(&self.buf_x, &layer.ffn_norm, &self.buf_x_norm, d, d, d_pad, eps, b, wg_norm);
                sync_t(self.queue, &self.api);
                if prof { t_norm += ts.elapsed().as_secs_f64() * 1000.0; }

                let [w_gate, w_up, w_down] = match layer.ffn {
                    Some(GpuFfn::Dense(ref m)) => m,
                    Some(GpuFfn::Experts(ref e)) => {
                        self.enqueue_experts(layer, e, b, prof.then_some(&mut t_moe));
                        if b >= 16 {
                            self.mark_layer();
                        }
                        continue;
                    }
                    Some(GpuFfn::Host(ref moe)) => {
                        let ts = std::time::Instant::now();
                        if !self.run_host_experts(layer, moe, b, pool) {
                            return;
                        }
                        t_host += ts.elapsed().as_secs_f64() * 1000.0;
                        continue;
                    }
                    None => unreachable!("a layer without its second half"),
                };

                // 7. W_gate + W_up + SiLU / ReLU^2 activation (stride m_pad)
                let ts = std::time::Instant::now();
                self.enqueue_mats(&self.buf_x_norm, b, &[(w_gate, &self.buf_gate, 0, m_pad), (w_up, &self.buf_up, 0, m_pad)]);
                sync_t(self.queue, &self.api);
                if prof { t_gu += ts.elapsed().as_secs_f64() * 1000.0; }

                let ts = std::time::Instant::now();
                self.enqueue_act(&self.buf_gate, &self.buf_up, m, m_pad, b, act);
                sync_t(self.queue, &self.api);
                if prof { t_act += ts.elapsed().as_secs_f64() * 1000.0; }

                // 8. Optional BitNet `ffn_sub_norm` in-place + W_down fused with residual add onto `buf_x`!
                let ts = std::time::Instant::now();
                if let Some(ref fsn) = layer.ffn_sub_norm {
                    self.enqueue_rmsnorm(&self.buf_gate, fsn, &self.buf_gate, m, m_pad, m_pad, eps, b, wg_norm);
                }
                self.enqueue_result(&self.buf_gate, b, w_down, layer.post_ffn_norm.as_ref(), layer.gain);
                sync_t(self.queue, &self.api);
                if prof { t_dn += ts.elapsed().as_secs_f64() * 1000.0; }
            }
            if b >= 16 {
                self.mark_layer();
            }
        }
        if prof {
            let tot = t_norm + t_qkv + t_rope + t_attn + t_wo + t_gu + t_act + t_dn + t_moe.iter().sum::<f64>() + t_host + t_gdn;
            eprintln!("[GPU PROF] b={b} layers={}: total={tot:.2}ms | norm={t_norm:.2} qkv={t_qkv:.2} rope={t_rope:.2} attn={t_attn:.2} gdn={t_gdn:.2} wo={t_wo:.2} gate_up={t_gu:.2} act={t_act:.2} down={t_dn:.2} | route={:.2} gate_up={:.2} down={:.2} sum={:.2} processor={t_host:.2}", self.layers.len(), t_moe[0], t_moe[1], t_moe[2], t_moe[3]);
        }
    }

    /// The experts of one layer: input `buf_x_norm`, the result is added to `buf_x`.
    unsafe fn enqueue_experts(&self, layer: &GpuLayer, e: &GpuExperts, b: usize, mut times: Option<&mut [f64; 4]>) {
        let api = &self.api;
        let (Some((p, bufs)), Some(k)) = (&self.moe, &self.kernels.moe) else { unreachable!("experts without their kernels") };
        let (d, ne, nu) = (self.cfg.hidden_size, p.n_expert, p.n_used);
        let (slots, ff_pad) = (b * nu, p.n_ff.next_multiple_of(256));
        let (d_pad, eps, wg) = (d.next_multiple_of(256), self.cfg.rms_eps, 128usize.min(self.device.max_wg_size));
        let gemma4 = e.gemma4.as_ref().zip(bufs.both.as_ref());
        let whole = |m: &GpuMatrix, size: usize| self.kernels.dot.as_ref().map(|d| (d, d.expert[m.kind.index()][size])).filter(|k| !k.1.is_null());
        // A few tokens rarely share an expert: each takes its own, with the same bits as alone.
        let alone = b == 1 || (b <= FEW && e.mats.iter().all(|m| whole(m, 0).is_some()));
        // Every expert has at most one group that is not full.
        let n_tasks = if alone { slots } else { slots.min(ne + slots / EXPERT_TOKENS) };
        let mut start = Instant::now();
        let mut lap = |i: usize| {
            if let Some(t) = times.as_deref_mut() {
                let _ = (api.clFinish)(self.queue);
                t[i] += start.elapsed().as_secs_f64() * 1000.0;
                start = Instant::now();
            }
        };
        if let Some(([gate, up, down], score)) = &e.shared {
            let (n, stride) = (gate.rows, gate.rows.next_multiple_of(256));
            self.enqueue_mats(&self.buf_x_norm, b, &[(gate, &self.buf_gate, 0, stride), (up, &self.buf_up, 0, stride)]);
            self.enqueue_act(&self.buf_gate, &self.buf_up, n, stride, b, self.act_kind());
            if let Some(score) = score {
                for (i, m) in [&self.buf_gate, &self.buf_x_norm, score].into_iter().enumerate() {
                    set_arg(api, k.scale, i as u32, &m.mem);
                }
                for (i, v) in [d, d_pad, n, stride].into_iter().enumerate() {
                    set_arg(api, k.scale, 3 + i as u32, &(v as u32));
                }
                enqueue_2d(api, self.queue, k.scale, 32, b, 32, 1);
            }
            match gemma4 {
                Some((g, both)) => {
                    self.enqueue_mats(&self.buf_gate, b, &[(down, both, 0, d)]);
                    self.enqueue_rmsnorm(both, &g.shared_post, both, d, d, d, eps, b, wg);
                }
                None => self.enqueue_result(&self.buf_gate, b, down, None, 1.0),
            }
        }
        // Gemma 4 has a norm for the router and one for the experts, both of the same hidden state.
        if let Some((g, _)) = gemma4 {
            self.enqueue_rmsnorm(&self.buf_x, &g.router_norm, &self.buf_x_norm, d, d, d_pad, eps, b, wg);
        }
        let bpr = d.div_ceil(256);
        let r = if b <= FEW { k.route_one } else { k.route_many };
        set_arg(api, r, 0, &e.router.mem);
        set_arg(api, r, 1, &self.buf_x_norm.mem);
        set_arg(api, r, 2, &bufs.logits.mem);
        if b <= FEW {
            set_arg(api, r, 3, &(bpr as u32));
            enqueue_2d(api, self.queue, r, ne * 32, b, 32, 1);
        } else {
            for (i, v) in [bpr, ne, 4096, b, 0, ne].into_iter().enumerate() {
                set_arg(api, r, 3 + i as u32, &(v as u32));
            }
            let local = 16 * b.min(64).div_ceil(8);
            enqueue_2d(api, self.queue, r, ne.div_ceil(64) * local, b.div_ceil(64), local, 1);
        }
        for (i, m) in [&bufs.logits, &bufs.chosen, &bufs.weights, &bufs.token_of, &bufs.slot_of, &bufs.tasks].into_iter().enumerate() {
            set_arg(api, k.select, i as u32, &m.mem);
        }
        for (i, v) in [ne, nu, usize::from(p.norm_topk), usize::from(p.gating == MoeGating::Sigmoid), usize::from(alone)].into_iter().enumerate() {
            set_arg(api, k.select, 6 + i as u32, &(v as u32));
        }
        set_arg(api, k.select, 11, &p.scale);
        set_arg(api, k.select, 12, &gemma4.map_or(bufs.weights.mem, |(g, _)| g.expert_scale.mem));
        set_arg(api, k.select, 13, &u32::from(gemma4.is_some()));
        enqueue_1d(api, self.queue, k.select, b * 64, 64);
        if !alone {
            for (i, m) in [&bufs.chosen, &bufs.token_of, &bufs.slot_of, &bufs.tasks].into_iter().enumerate() {
                set_arg(api, k.group, i as u32, &m.mem);
            }
            for (i, v) in [ne, nu, slots, n_tasks].into_iter().enumerate() {
                set_arg(api, k.group, 4 + i as u32, &(v as u32));
            }
            let _ = (api.clSetKernelArg)(k.group, 8, slots, ptr::null());
            enqueue_1d(api, self.queue, k.group, 128, 128);
        }
        if let Some((g, _)) = gemma4 {
            self.enqueue_rmsnorm(&self.buf_x, &g.expert_norm, &self.buf_x_norm, d, d, d_pad, eps, b, wg);
        }
        lap(0);

        let run = |x: &GpuBuf, inputs: usize, tokens: &GpuBuf, jobs: &[(&GpuMatrix, &GpuBuf, usize)]| {
            let (size, toks) = if alone { (0, 1) } else { (1, b) };
            if let Some((dot, _)) = jobs.iter().find_map(|j| whole(j.0, size)) {
                enqueue_quant(api, self.queue, dot, x, &self.buf_quant, jobs[0].0.bpr, inputs);
            }
            for &(mat, out, stride) in jobs {
                match whole(mat, size) {
                    Some((_, k)) => enqueue_expert_dot(api, self.queue, k, mat, &self.buf_quant, out, stride, tokens, &bufs.tasks, n_tasks, toks),
                    None => enqueue_expert_float(api, self.queue, k, mat, x, out, stride, tokens, &bufs.tasks, n_tasks, toks),
                }
            }
        };
        let [gate, up, down] = &e.mats;
        run(&self.buf_x_norm, b, &bufs.token_of, &[(gate, &self.buf_gate, ff_pad), (up, &self.buf_up, ff_pad)]);
        let km = self.kernels.act_mul;
        set_arg(api, km, 0, &self.buf_gate.mem);
        set_arg(api, km, 1, &self.buf_up.mem);
        for (i, v) in [p.n_ff, ff_pad, slots * ff_pad, self.act_kind() as usize].into_iter().enumerate() {
            set_arg(api, km, 2 + i as u32, &(v as u32));
        }
        enqueue_1d(api, self.queue, km, slots * ff_pad, 128);
        lap(1);
        run(&self.buf_gate, slots, &bufs.same, &[(down, &bufs.y, d)]);
        lap(2);
        let to = if gemma4.is_some() { &self.buf_x_norm } else { &self.buf_x };
        for (i, m) in [&bufs.y, &bufs.weights, &bufs.slot_of, to].into_iter().enumerate() {
            set_arg(api, k.sum, i as u32, &m.mem);
        }
        set_arg(api, k.sum, 4, &(d as u32));
        set_arg(api, k.sum, 5, &(nu as u32));
        set_arg(api, k.sum, 6, &u32::from(gemma4.is_none()));
        enqueue_2d(api, self.queue, k.sum, d.next_multiple_of(64), b, 64, 1);
        if let (Some((g, both)), Some(norm)) = (gemma4, &layer.post_ffn_norm) {
            self.enqueue_add_norm(&self.buf_x_norm, &g.routed_post, both, 1.0, b);
            self.enqueue_add_norm(both, norm, &self.buf_x, layer.gain, b);
        }
        lap(3);
    }

    /// Steps 1 to 5 of `gdn.rs` for `b` tokens: input `buf_x_norm`, the result is added to `buf_x`.
    unsafe fn enqueue_gdn(&self, g: &GpuGdn, w_out: &GpuMatrix, b: usize, fresh: bool) {
        let api = &self.api;
        let Some((dims, k, bufs)) = &self.gdn else { unreachable!("a Gated DeltaNet layer without its kernels") };
        let (d, cd, vd, nv, hist) = (dims.d, dims.conv_dim(), dims.value_dim(), dims.n_v, dims.conv_k - 1);
        let [qkv, z, alpha, beta] = &bufs.parts;
        let [w_qkv, w_z, w_alpha, w_beta] = &g.mats;
        self.enqueue_mats(&self.buf_x_norm, b, &[(w_qkv, qkv, 0, cd), (w_z, z, 0, vd), (w_alpha, alpha, 0, nv), (w_beta, beta, 0, nv)]);
        let fresh = usize::from(fresh);
        let args = |k: ClKernel, mems: &[&GpuBuf], nums: &[usize]| {
            mems.iter().enumerate().for_each(|(i, m)| set_arg(api, k, i as u32, &m.mem));
            nums.iter().enumerate().for_each(|(i, &n)| set_arg(api, k, (mems.len() + i) as u32, &(n as u32)));
            (mems.len() + nums.len()) as u32
        };
        let eps = &self.cfg.rms_eps;
        let at = args(k.conv, &[qkv, &g.state, &g.conv_w, &bufs.conv], &[d, cd, hist, 2 * dims.n_k, fresh]);
        set_arg(api, k.conv, at, eps);
        enqueue_2d(api, self.queue, k.conv, cd / d * 32, b, 32, 1);
        if hist > 0 {
            args(k.keep, &[qkv, &g.state], &[cd, hist, b, fresh]);
            enqueue_1d(api, self.queue, k.keep, cd, 4);
        }
        let mems = [&bufs.conv, alpha, beta, &g.dt_bias, &g.a, &g.state, &bufs.o];
        let at = args(k.delta, &mems, &[d, dims.n_k, nv, b, dims.conv_state_len(), fresh]);
        let _ = (api.clSetKernelArg)(k.delta, at, k.rows * d * 4, ptr::null());
        enqueue_1d(api, self.queue, k.delta, nv * d, k.rows);
        let at = args(k.out, &[&bufs.o, z, &g.norm], &[d, vd]);
        set_arg(api, k.out, at, eps);
        enqueue_2d(api, self.queue, k.out, nv * 32, b, 32, 1);
        self.enqueue_result(&bufs.o, b, w_out, None, 1.0);
    }

    /// The experts of one layer by the processor. `false`: the card has stopped.
    fn run_host_experts(&self, layer: &GpuLayer, moe: &MoeFfn, b: usize, pool: &SubCorePool) -> bool {
        let (Some((p, bufs)), Some(k)) = (&self.moe, &self.kernels.moe) else { unreachable!("experts without their kernels") };
        let d = self.cfg.hidden_size;
        let d_pad = d.next_multiple_of(256);
        let mut guard = self.host_scratch.borrow_mut();
        let (scratch, out, x) = &mut *guard;
        scratch.ensure_input(b, d_pad);
        if !self.read([(self.buf_x_norm.mem, 0)], [&mut scratch.xn[..b * d_pad]]) {
            return false;
        }
        // Only Gemma 4 needs the hidden states before the norm too.
        x.resize(if p.gemma4 { b * d } else { 0 }, 0.0);
        if p.gemma4 && !self.read([(self.buf_x.mem, 0)], [&mut x[..]]) {
            return false;
        }
        if d != d_pad {
            (1..b).for_each(|i| scratch.xn.copy_within(i * d_pad..i * d_pad + d, i * d));
        }
        if out.len() < b * d {
            out.resize(b * d, 0.0);
        }
        // SAFETY: `out` holds `b` rows of `d`.
        unsafe { moe.forward(b, x, scratch, out.as_mut_ptr(), d, pool) };
        self.write(bufs.y.mem, &out[..b * d]);
        // SAFETY: both buffers hold `b * d` numbers.
        unsafe {
            if let Some(ref norm) = layer.post_ffn_norm {
                self.enqueue_add_norm(&bufs.y, norm, &self.buf_x, layer.gain, b);
                return true;
            }
            set_arg(&self.api, k.add, 0, &bufs.y.mem);
            set_arg(&self.api, k.add, 1, &self.buf_x.mem);
            enqueue_1d(&self.api, self.queue, k.add, b * d, 32);
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn enqueue_rmsnorm(
        &self,
        x: &GpuBuf,
        w: &GpuBuf,
        out: &GpuBuf,
        dim: usize,
        in_stride: usize,
        out_stride: usize,
        eps: f32,
        b: usize,
        wg: usize,
    ) {
        let k = self.kernels.rmsnorm;
        let zero = 0u32;
        set_arg(&self.api, k, 0, &x.mem);
        set_arg(&self.api, k, 1, &w.mem);
        set_arg(&self.api, k, 2, &out.mem);
        set_arg(&self.api, k, 3, &(dim as u32));
        set_arg(&self.api, k, 4, &eps);
        set_arg(&self.api, k, 5, &zero);
        set_arg(&self.api, k, 6, &zero);
        set_arg(&self.api, k, 7, &(in_stride as u32));
        set_arg(&self.api, k, 8, &(out_stride as u32));
        set_arg(&self.api, k, 9, &0u32);
        enqueue_2d(&self.api, self.queue, k, wg, b, wg, 1);
    }

    /// The activation of the feed-forward half, for `enqueue_act`.
    fn act_kind(&self) -> u32 {
        if self.cfg.is_relu2 { 1 } else if self.cfg.gelu { 3 } else { 0 }
    }

    /// `x *= act(..)` for `b` rows of `n` values. `kind`: 0 SiLU, 1 ReLU^2 and 3 GELU of `x`, times `by`; 2 `x` times the sigmoid of `by`.
    unsafe fn enqueue_act(&self, x: &GpuBuf, by: &GpuBuf, n: usize, stride: usize, b: usize, kind: u32) {
        let k = self.kernels.act_mul;
        set_arg(&self.api, k, 0, &x.mem);
        set_arg(&self.api, k, 1, &by.mem);
        for (i, v) in [n as u32, stride as u32, (b * stride) as u32, kind].into_iter().enumerate() {
            set_arg(&self.api, k, 2 + i as u32, &v);
        }
        enqueue_1d(&self.api, self.queue, k, (b * stride).next_multiple_of(128), 128);
    }

    /// The last matrix of attention or of the feed-forward half: `buf_x += mat * x`, or the norm of the product when there is one,
    /// and then `buf_x *= gain`.
    unsafe fn enqueue_result(&self, x: &GpuBuf, b: usize, mat: &GpuMatrix, norm: Option<&GpuBuf>, gain: f32) {
        let d = self.cfg.hidden_size;
        let Some(norm) = norm else { return self.enqueue_mats(x, b, &[(mat, &self.buf_x, 1, d)]) };
        self.enqueue_mats(x, b, &[(mat, &self.buf_x_norm, 0, d)]);
        self.enqueue_add_norm(&self.buf_x_norm, norm, &self.buf_x, gain, b);
    }

    /// `to = (to + norm(x)) * gain` for `b` rows of the hidden size.
    unsafe fn enqueue_add_norm(&self, x: &GpuBuf, norm: &GpuBuf, to: &GpuBuf, gain: f32, b: usize) {
        let (d, k) = (self.cfg.hidden_size, self.kernels.rmsnorm);
        for (i, m) in [x, norm, to].into_iter().enumerate() {
            set_arg(&self.api, k, i as u32, &m.mem);
        }
        set_arg(&self.api, k, 4, &self.cfg.post_norm_eps);
        set_arg(&self.api, k, 10, &gain);
        for (i, v) in [(3, d), (5, 0), (6, 0), (7, d), (8, d), (9, 1)] {
            set_arg(&self.api, k, i, &(v as u32));
        }
        let wg = 128usize.min(self.device.max_wg_size);
        enqueue_2d(&self.api, self.queue, k, wg, b, wg, 1);
    }

    /// Multiplies the matrices of `jobs` (matrix, result, add to the result, stride of the result) by the same input.
    unsafe fn enqueue_mats(&self, x: &GpuBuf, b: usize, jobs: &[(&GpuMatrix, &GpuBuf, u32, usize)]) {
        let fits = |m: &GpuMatrix| self.kernels.dot.as_ref().filter(|d| !d.few[m.kind.index()][0].is_null());
        if let Some(d) = jobs.iter().find_map(|j| fits(j.0)) {
            enqueue_quant(&self.api, self.queue, d, x, &self.buf_quant, jobs[0].0.bpr, b);
        }
        for &(mat, out, add_res, out_stride) in jobs {
            match fits(mat) {
                Some(d) => enqueue_dot(&self.api, self.queue, d, mat, &self.buf_quant, out, b, add_res, out_stride),
                None => enqueue_matmul(&self.api, self.queue, &self.kernels, mat, x, out, b, add_res, out_stride),
            }
        }
    }
}

// ============================================================================
// OPENCL LOW-LEVEL HELPERS
// ============================================================================

/// Multiplies a 14 MiB matrix (larger than a laptop's cache) by one token on the GPU, with the kernel that writes, and
/// on the CPU: `(gpu_gb_per_s, cpu_gb_per_s)`. Takes about 0.1 s, most of it to wake the card.
/// The card gets 0 when it gives an error, no answer or other numbers than the CPU.
/// The matrix is Q4, or that of BitNet (`ternary`): there the card has no whole-number kernel, and the CPU needs few steps.
fn benchmark_gpu_vs_cpu_probe(
    api: &OpenClApi,
    ctx: ClContext,
    queue: ClCommandQueue,
    kernels: &GpuKernels,
    pool: &SubCorePool,
    ternary: bool,
) -> (f64, f64) {
    let rows = 4096usize;
    let (kind, tile_stride, bpr) = if ternary {
        (GpuMatKind::I2S { scale: 1.0 }, std::mem::size_of::<Tile4x256I2S>(), 54usize)
    } else {
        (GpuMatKind::Q4, std::mem::size_of::<Tile4x256Q4>(), 24usize)
    };
    let cols = bpr * 256;
    let n_rg = rows / 4;
    let n_tiles = n_rg * bpr;
    let total_bytes = n_tiles * tile_stride;

    let q4 = Tile4x256Q4 {
        d_f16: [0x3C00; 4],
        dmin_f16: [0; 4],
        sc: [[1; 4]; 8],
        mn: [[0; 8]; 4],
        qs: [[[0x11; 32]; 4]; 4],
    };
    let tiles_q4 = vec![q4; if ternary { 0 } else { n_tiles }];
    let tiles_i2s = vec![Tile4x256I2S { qs: [[[0x99; 32]; 4]; 2] }; if ternary { n_tiles } else { 0 }];
    let x_f32 = vec![0.25f32; cols];
    let mut act = vec![Q8KBlock::default(); bpr];
    quantize_f32_to_q8k(&x_f32, &mut act);
    let mut act_i8 = ActI8::new(cols);
    act_i8.quantize_from_f32(&x_f32);

    let iters = 4usize;
    let bytes_total = (total_bytes * iters) as f64;

    // 1. CPU GEMV probe (warm up 1 pass, time `iters` passes)
    let run_cpu_pass = || {
        pool.parallel_for(n_rg / 16, |_tid, t_idx| {
            let gs = t_idx * 16;
            let ge = (gs + 16).min(n_rg);
            let mut sink = 0.0f32;
            for g in gs..ge {
                let row = g * bpr..(g + 1) * bpr;
                let v = if ternary { gemv_tile4_i2s_w158a8(&tiles_i2s[row], &act_i8, 1.0) } else { gemv_tile4_q4(&tiles_q4[row], &act) };
                sink += v[0];
            }
            std::hint::black_box(sink);
        });
    };
    pool.enter_burst();
    run_cpu_pass();
    let t_cpu = std::time::Instant::now();
    for _ in 0..iters {
        run_cpu_pass();
    }
    let cpu_s = t_cpu.elapsed().as_secs_f64().max(1e-6);
    pool.exit_burst();
    let cpu_gbs = (bytes_total / 1e9) / cpu_s;
    // All rows are the same.
    let want = if ternary { gemv_tile4_i2s_w158a8(&tiles_i2s[..bpr], &act_i8, 1.0)[0] } else { gemv_tile4_q4(&tiles_q4[..bpr], &act)[0] };

    // 2. GPU GEMV probe
    let mut used = 0usize;
    let first = if ternary { tiles_i2s.as_ptr() as *const u8 } else { tiles_q4.as_ptr() as *const u8 };
    let tile_bytes = unsafe { std::slice::from_raw_parts(first, total_bytes) };
    let Ok(g_tiles) = alloc_copy_bytes(api, ctx, tile_bytes, &mut used) else {
        return (0.0, cpu_gbs);
    };
    let Ok(g_x) = alloc_copy_f32(api, ctx, &x_f32, &mut used) else {
        unsafe { let _ = (api.clReleaseMemObject)(g_tiles.mem); }
        return (0.0, cpu_gbs);
    };
    let Ok(g_out) = alloc_rw(api, ctx, rows * 4, &mut used) else {
        unsafe {
            let _ = (api.clReleaseMemObject)(g_tiles.mem);
            let _ = (api.clReleaseMemObject)(g_x.mem);
        }
        return (0.0, cpu_gbs);
    };

    let whole = kernels.dot.as_ref().filter(|d| !d.few[kind.index()][0].is_null());
    let quant = match whole.map(|_| alloc_quant(api, ctx, 1, cols, &mut used)) {
        Some(Err(_)) => {
            unsafe {
                for b in [&g_tiles, &g_x, &g_out] {
                    let _ = (api.clReleaseMemObject)(b.mem);
                }
            }
            return (0.0, cpu_gbs);
        }
        Some(Ok(q)) => Some(q),
        None => None,
    };
    let mat = GpuMatrix { kind, rows, bpr, tile_stride, buf: g_tiles };
    let gpu_s = unsafe {
        let passes = || {
            let t = std::time::Instant::now();
            for _ in 0..iters {
                match (whole, &quant) {
                    (Some(d), Some(q)) => {
                        enqueue_quant(api, queue, d, &g_x, q, bpr, 1);
                        enqueue_dot(api, queue, d, &mat, q, &g_out, 1, 0, rows);
                    }
                    _ => enqueue_matmul(api, queue, kernels, &mat, &g_x, &g_out, 1, 0, rows),
                }
            }
            let mut ev: ClEvent = ptr::null_mut();
            let done = !api.stopped()
                && api.check((api.clEnqueueMarkerWithWaitList)(queue, 0, ptr::null(), &mut ev))
                && api.check((api.clFlush)(queue))
                && api.wait_event(ev, PROBE_ANSWER_AFTER);
            done.then(|| t.elapsed().as_secs_f64().max(1e-6))
        };
        // A sleeping card needs some time to reach its clock.
        let start = std::time::Instant::now();
        let mut best = f64::MAX;
        while best == f64::MAX || start.elapsed() < Duration::from_millis(80) {
            // Every call into the driver of a stopped card may hang: its buffers are left as they are.
            let Some(s) = passes() else { return (0.0, cpu_gbs) };
            best = best.min(s);
        }
        let mut got = vec![0f32; rows];
        let mut ev: ClEvent = ptr::null_mut();
        let dst = got.as_mut_ptr() as *mut c_void;
        let read = api.check((api.clEnqueueReadBuffer)(
            queue, g_out.mem, CL_FALSE, 0, rows * 4, dst, 0, ptr::null(), &mut ev as *mut ClEvent as *mut c_void,
        )) && api.check((api.clFlush)(queue))
            && api.wait_event(ev, PROBE_ANSWER_AFTER);
        if !read {
            // The card may still write there.
            std::mem::forget(got);
            return (0.0, cpu_gbs);
        }
        if got.iter().any(|g| !((g - want).abs() <= 0.01 * want.abs())) {
            if gpu_profile_enabled() {
                eprintln!("[GPU PROF] probe: {} from the card, {want} from the processor", got[0]);
            }
            best = f64::INFINITY;
        }
        for b in [&mat.buf, &g_x, &g_out].into_iter().chain(quant.iter().flatten()) {
            let _ = (api.clReleaseMemObject)(b.mem);
        }
        best
    };
    let gpu_gbs = (bytes_total / 1e9) / gpu_s;
    (gpu_gbs, cpu_gbs)
}

#[inline]
fn gpu_profile_enabled() -> bool {
    static PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PROF.get_or_init(|| std::env::var_os("BEEBIT_GPU_PROFILE").is_some())
}

#[inline]
unsafe fn set_arg<T>(api: &OpenClApi, k: ClKernel, idx: u32, val: &T) {
    let err = (api.clSetKernelArg)(k, idx, std::mem::size_of::<T>(), val as *const T as *const c_void);
    debug_assert_eq!(err, CL_SUCCESS, "clSetKernelArg({idx}) failed: {err}");
}

/// Multiplies `mat` by `b` tokens of `x`, one kernel for a single token and another for many.
#[allow(clippy::too_many_arguments)]
unsafe fn enqueue_matmul(
    api: &OpenClApi,
    queue: ClCommandQueue,
    kernels: &GpuKernels,
    mat: &GpuMatrix,
    x: &GpuBuf,
    out: &GpuBuf,
    b: usize,
    add_res: u32,
    out_stride: usize,
) {
    let kind = mat.kind.index();
    let k = if b == 1 { kernels.gemv[kind] } else { kernels.gemm[kind] };
    set_arg(api, k, 0, &mat.buf.mem);
    set_arg(api, k, 1, &x.mem);
    set_arg(api, k, 2, &out.mem);
    set_arg(api, k, 3, &(mat.bpr as u32));
    set_arg(api, k, 4, &(mat.rows as u32));
    match mat.kind {
        GpuMatKind::I2S { scale } => set_arg(api, k, 5, &scale),
        _ => set_arg(api, k, 5, &(mat.tile_stride as u32)),
    }
    if b == 1 {
        set_arg(api, k, 6, &add_res);
        // 4 warps of 32 lanes make 16 rows, 8 lanes a row.
        enqueue_1d(api, queue, k, mat.rows.div_ceil(16) * 128, 128);
    } else {
        set_arg(api, k, 6, &(b as u32));
        set_arg(api, k, 7, &add_res);
        set_arg(api, k, 8, &(out_stride as u32));
        // One group makes 64 rows of up to 64 tokens; 16 threads for every 8 tokens.
        let local = 16 * b.min(64).div_ceil(8);
        enqueue_2d(api, queue, k, mat.rows.div_ceil(64) * local, b.div_ceil(64), local, 1);
    }
}

/// A window that takes in every key.
const NO_WINDOW: usize = i32::MAX as usize;

/// What the three kinds of attention need to know of a layer.
struct AttnShape {
    heads: usize,
    /// Head size, and that times the heads of the past.
    hd: usize,
    kv_dim: usize,
    /// Factor on the scores.
    scale: f32,
    /// A token sees itself and the keys before it, so many in all.
    window: usize,
    out_stride: usize,
}

/// Attention of one token over the past of `end` keys; `bufs`: queries, keys, values, the parts, the result.
unsafe fn enqueue_attn_one(
    api: &OpenClApi,
    queue: ClCommandQueue,
    kernels: &AttnKernels,
    bufs: [&GpuBuf; 5],
    shape: &AttnShape,
    end: usize,
    b: usize,
) {
    let &AttnShape { heads, hd, kv_dim, scale, window, out_stride } = shape;
    let (k, j) = (kernels.attn_one, kernels.attn_join);
    for (i, b) in bufs[..4].iter().enumerate() {
        set_arg(api, k, i as u32, &b.mem);
    }
    set_arg(api, k, 8, &scale);
    set_arg(api, k, 10, &(window as u32));
    set_arg(api, j, 0, &bufs[3].mem);
    set_arg(api, j, 1, &bufs[4].mem);
    let mut first = 0;
    while first < b {
        // Tokens whose past is cut the same way go together.
        let (keys, segs) = attn_stretch((end + first).min(window));
        let room = bufs[3].bytes / (segs * (heads * hd + 2 * heads) * 4);
        let toks = (first..b).take_while(|t| attn_stretch((end + t).min(window)) == (keys, segs)).count().min(room);
        for (i, v) in [heads, kv_dim, end + first, keys].into_iter().enumerate() {
            set_arg(api, k, 4 + i as u32, &(v as u32));
        }
        set_arg(api, k, 9, &(first as u32));
        enqueue(api, queue, k, [kv_dim / hd * (hd / 2), segs, toks], [hd / 2, 1, 1]);
        for (i, v) in [heads, segs, out_stride, first].into_iter().enumerate() {
            set_arg(api, j, 2 + i as u32, &(v as u32));
        }
        enqueue_2d(api, queue, j, out_stride.next_multiple_of(64), toks, 64, 1);
        first += toks;
    }
}

/// Attention of `b` tokens; `bufs`: queries, keys, values, the result.
unsafe fn enqueue_attn_batch(
    api: &OpenClApi,
    queue: ClCommandQueue,
    kernels: &AttnKernels,
    bufs: [&GpuBuf; 4],
    shape: &AttnShape,
    start_pos: usize,
    b: usize,
) {
    let &AttnShape { heads, hd, kv_dim, scale, window, out_stride } = shape;
    let (k, nq) = (kernels.attn_batch, kernels.attn_nq);
    let kv_heads = kv_dim / hd;
    for (i, m) in bufs.iter().enumerate() {
        set_arg(api, k, i as u32, &m.mem);
    }
    for (i, v) in [(4, heads), (5, kv_dim), (6, start_pos), (8, out_stride), (9, b), (10, window)] {
        set_arg(api, k, i, &(v as u32));
    }
    set_arg(api, k, 7, &scale);
    enqueue_2d(api, queue, k, kv_heads * 2 * nq, b.div_ceil(nq / (heads / kv_heads)), 2 * nq, 1);
}

/// The same with the simple kernel, for head sizes that the others do not take.
unsafe fn enqueue_attn_plain(
    api: &OpenClApi,
    queue: ClCommandQueue,
    kernels: &AttnKernels,
    bufs: [&GpuBuf; 4],
    shape: &AttnShape,
    start_pos: usize,
    b: usize,
) {
    let &AttnShape { heads, hd, kv_dim, scale, window, out_stride } = shape;
    let k = kernels.gqa_attn;
    for (i, m) in bufs.iter().enumerate() {
        set_arg(api, k, i as u32, &m.mem);
    }
    for (i, v) in [(4, heads), (5, kv_dim), (6, hd), (7, heads * hd / kv_dim), (8, start_pos), (10, out_stride), (11, window)] {
        set_arg(api, k, i, &(v as u32));
    }
    set_arg(api, k, 9, &scale);
    enqueue_2d(api, queue, k, heads * hd.min(256), b, hd.min(256), 1);
}

/// Turns `b` tokens of `x` into 8 bits.
unsafe fn enqueue_quant(api: &OpenClApi, queue: ClCommandQueue, dot: &DotKernels, x: &GpuBuf, quant: &[GpuBuf; 3], bpr: usize, b: usize) {
    set_arg(api, dot.quant, 0, &x.mem);
    for (i, q) in quant.iter().enumerate() {
        set_arg(api, dot.quant, 1 + i as u32, &q.mem);
    }
    set_arg(api, dot.quant, 4, &(bpr as u32));
    enqueue_2d(api, queue, dot.quant, bpr * 32, b, 32, 1);
}

/// `enqueue_matmul` for the 8-bit inputs that `enqueue_quant` has made.
#[allow(clippy::too_many_arguments)]
unsafe fn enqueue_dot(
    api: &OpenClApi,
    queue: ClCommandQueue,
    dot: &DotKernels,
    mat: &GpuMatrix,
    quant: &[GpuBuf; 3],
    out: &GpuBuf,
    b: usize,
    add_res: u32,
    out_stride: usize,
) {
    let kind = mat.kind.index();
    let size = usize::from(b <= DOT_TOKENS[1]);
    let k = match FEW_TOKENS.iter().position(|&t| b <= t) {
        Some(i) => dot.few[kind][i],
        None => dot.gemm[kind][size],
    };
    set_arg(api, k, 0, &mat.buf.mem);
    for (i, q) in quant.iter().enumerate() {
        set_arg(api, k, 1 + i as u32, &q.mem);
    }
    set_arg(api, k, 4, &out.mem);
    for (i, v) in [mat.bpr, mat.rows, mat.tile_stride, b, add_res as usize, out_stride].into_iter().enumerate() {
        set_arg(api, k, 5 + i as u32, &(v as u32));
    }
    if b <= FEW {
        // 128 threads make 16 rows.
        enqueue_1d(api, queue, k, mat.rows.div_ceil(16) * 128, 128);
        return;
    }
    let toks = DOT_TOKENS[size];
    enqueue_2d(api, queue, k, mat.rows.div_ceil(64) * 2 * toks, b.div_ceil(toks), 2 * toks, 1);
}

/// `enqueue_dot` with a kernel of `DotKernels::expert`: every task takes the tokens of one expert.
#[allow(clippy::too_many_arguments)]
unsafe fn enqueue_expert_dot(
    api: &OpenClApi,
    queue: ClCommandQueue,
    k: ClKernel,
    mat: &GpuMatrix,
    quant: &[GpuBuf; 3],
    out: &GpuBuf,
    out_stride: usize,
    tokens: &GpuBuf,
    tasks: &GpuBuf,
    n_tasks: usize,
    b: usize,
) {
    set_arg(api, k, 0, &mat.buf.mem);
    for (i, q) in quant.iter().enumerate() {
        set_arg(api, k, 1 + i as u32, &q.mem);
    }
    set_arg(api, k, 4, &out.mem);
    for (i, v) in [mat.bpr, mat.rows, mat.tile_stride, 0, 0, out_stride].into_iter().enumerate() {
        set_arg(api, k, 5 + i as u32, &(v as u32));
    }
    set_arg(api, k, 11, &tokens.mem);
    set_arg(api, k, 12, &tasks.mem);
    let (rows, threads) = if b == 1 { (16, 128) } else { (64, 32) };
    enqueue_2d(api, queue, k, mat.rows.div_ceil(rows) * threads, n_tasks, threads, 1);
}

/// `enqueue_matmul` for tokens grouped by expert.
#[allow(clippy::too_many_arguments)]
unsafe fn enqueue_expert_float(
    api: &OpenClApi,
    queue: ClCommandQueue,
    kernels: &MoeKernels,
    mat: &GpuMatrix,
    x: &GpuBuf,
    out: &GpuBuf,
    out_stride: usize,
    tokens: &GpuBuf,
    tasks: &GpuBuf,
    n_tasks: usize,
    b: usize,
) {
    let k = kernels.gemm[mat.kind.index()];
    for (i, m) in [&mat.buf, x, out].into_iter().enumerate() {
        set_arg(api, k, i as u32, &m.mem);
    }
    for (i, v) in [mat.bpr, mat.rows, mat.tile_stride, 0, 0, out_stride].into_iter().enumerate() {
        set_arg(api, k, 3 + i as u32, &(v as u32));
    }
    set_arg(api, k, 9, &tokens.mem);
    set_arg(api, k, 10, &tasks.mem);
    // 16 threads for every 8 tokens.
    let local = 16 * b.min(EXPERT_TOKENS).div_ceil(8);
    enqueue_2d(api, queue, k, mat.rows.div_ceil(64) * local, n_tasks, local, 1);
}

#[inline]
unsafe fn enqueue_1d(api: &OpenClApi, q: ClCommandQueue, k: ClKernel, global: usize, local: usize) {
    if api.stopped() {
        return;
    }
    let err = (api.clEnqueueNDRangeKernel)(
        q,
        k,
        1,
        ptr::null(),
        &global,
        &local,
        0,
        ptr::null(),
        ptr::null_mut(),
    );
    api.check(err);
}

#[inline]
unsafe fn enqueue_2d(
    api: &OpenClApi,
    q: ClCommandQueue,
    k: ClKernel,
    gx: usize,
    gy: usize,
    lx: usize,
    ly: usize,
) {
    enqueue(api, q, k, [gx, gy], [lx, ly]);
}

unsafe fn enqueue<const N: usize>(api: &OpenClApi, q: ClCommandQueue, k: ClKernel, global: [usize; N], local: [usize; N]) {
    if api.stopped() {
        return;
    }
    let err = (api.clEnqueueNDRangeKernel)(q, k, N as _, ptr::null(), global.as_ptr(), local.as_ptr(), 0, ptr::null(), ptr::null_mut());
    api.check(err);
}

fn alloc_rw(api: &OpenClApi, ctx: ClContext, bytes: usize, used: &mut usize) -> Result<GpuBuf, String> {
    let sz = bytes.max(16);
    let mut err: ClInt = 0;
    let mem = unsafe { (api.clCreateBuffer)(ctx, CL_MEM_READ_WRITE, sz, ptr::null_mut(), &mut err) };
    if err != CL_SUCCESS || mem.is_null() {
        return Err(format!("clCreateBuffer(RW, {sz}B) failed: {err}"));
    }
    *used += sz;
    Ok(GpuBuf { mem, bytes: sz })
}

/// Block `blk` of the `Q6_K` rows `row .. row + 4` as one `Tile4x256Q6` in the order of the kernels; rows past the end are zero.
fn q6_tile_for_gpu(m: &RowMatrixQ8, row: usize, blk: usize, out: &mut [u8]) {
    for r in 0..4 {
        let Some(b) = m.data.as_slice().get(((row + r) * m.row_bytes + blk * 210)..).and_then(|b| b.first_chunk::<210>()) else {
            out[2 * r..2 * r + 2].fill(0);
            continue;
        };
        out[2 * r..2 * r + 2].copy_from_slice(&b[208..210]);
        for i in 0..16 {
            out[8 + i * 4 + r] = b[192 + i];
        }
        for h in 0..2 {
            // Low nibbles: sub-blocks 0 and 1 of the half, then 2 and 3.
            let (a, c) = (&b[h * 64..h * 64 + 32], &b[h * 64 + 32..h * 64 + 64]);
            let at = 72 + h * 256 + r * 32;
            for l in 0..32 {
                out[at + l] = (a[l] & 15) | (c[l] << 4);
                out[at + 128 + l] = (a[l] >> 4) | (c[l] & 0xF0);
            }
            let at = 584 + h * 128 + r * 32;
            out[at..at + 32].copy_from_slice(&b[128 + h * 32..160 + h * 32]);
        }
    }
}

/// Buffers of the 8-bit inputs for `b` tokens of up to `cols` values.
fn alloc_quant(api: &OpenClApi, ctx: ClContext, b: usize, cols: usize, used: &mut usize) -> Result<[GpuBuf; 3], String> {
    Ok([alloc_rw(api, ctx, b * cols, used)?, alloc_rw(api, ctx, b * cols / 64, used)?, alloc_rw(api, ctx, b * cols / 8, used)?])
}

fn alloc_copy_bytes(
    api: &OpenClApi,
    ctx: ClContext,
    src: &[u8],
    used: &mut usize,
) -> Result<GpuBuf, String> {
    let sz = src.len().max(16);
    let mut err: ClInt = 0;
    let mem = if src.is_empty() {
        unsafe { (api.clCreateBuffer)(ctx, CL_MEM_READ_ONLY, sz, ptr::null_mut(), &mut err) }
    } else {
        unsafe {
            (api.clCreateBuffer)(
                ctx,
                CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                src.len(),
                src.as_ptr() as *mut c_void,
                &mut err,
            )
        }
    };
    if err != CL_SUCCESS || mem.is_null() {
        return Err(format!("clCreateBuffer(RO, {sz}B) failed: {err}"));
    }
    *used += sz;
    Ok(GpuBuf { mem, bytes: sz })
}

fn alloc_copy_f32(
    api: &OpenClApi,
    ctx: ClContext,
    src: &[f32],
    used: &mut usize,
) -> Result<GpuBuf, String> {
    let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4) };
    alloc_copy_bytes(api, ctx, bytes, used)
}

/// Bytes of tiles after `f`.
fn changed_tiles<T: TileFormat + Copy, U: Copy>(data: &AlignedBytes, f: impl Fn(&T) -> U) -> Vec<u8> {
    let n = std::mem::size_of::<U>();
    let mut out = Vec::with_capacity(data.len());
    for t in tiles_from_bytes::<T>(data) {
        let t = f(t);
        // SAFETY: a tile is plain bytes without padding.
        out.extend_from_slice(unsafe { std::slice::from_raw_parts(&t as *const U as *const u8, n) });
    }
    out
}

/// The format of `mat` on the card, the size of a tile, and the tiles in the order of the kernels.
fn tiles_for_gpu(mat: &TiledMatrix) -> Result<(GpuMatKind, usize, Cow<'_, [u8]>), String> {
    Ok(match mat {
        TiledMatrix::Q4 { data, .. } => {
            (GpuMatKind::Q4, std::mem::size_of::<Tile4x256Q4>(), changed_tiles(data, Tile4x256Q4::for_gpu).into())
        }
        TiledMatrix::Q5K { data, .. } => {
            (GpuMatKind::Q5K, std::mem::size_of::<Tile4x256Q5K>(), changed_tiles(data, Tile4x256Q5K::for_gpu).into())
        }
        TiledMatrix::Q6 { data, .. } => {
            (GpuMatKind::Q6, std::mem::size_of::<Tile4x256Q6>(), changed_tiles(data, Tile4x256Q6::for_gpu).into())
        }
        TiledMatrix::Q4_0 { data, .. } => (GpuMatKind::Q4_0, std::mem::size_of::<Tile4x256Q4_0>(), data.as_slice().into()),
        TiledMatrix::Q4_1 { data, .. } => (GpuMatKind::Q4_1, std::mem::size_of::<Tile4x256Q4_1>(), data.as_slice().into()),
        TiledMatrix::Q5_0 { data, .. } => (GpuMatKind::Q5_0, std::mem::size_of::<Tile4x256Q5_0>(), data.as_slice().into()),
        TiledMatrix::I2S { scale, data, .. } => {
            (GpuMatKind::I2S { scale: *scale }, std::mem::size_of::<Tile4x256I2S>(), data.as_slice().into())
        }
        TiledMatrix::Q8 { data, .. } => (GpuMatKind::Q8, std::mem::size_of::<Tile4x256Q8>(), data.as_slice().into()),
        TiledMatrix::Q3K { data, .. } => {
            (GpuMatKind::Q3K, std::mem::size_of::<Tile4x256Q3K>(), changed_tiles(data, Tile4x256Q3K::for_gpu).into())
        }
        TiledMatrix::Q2K { data, .. } => {
            (GpuMatKind::Q2K, std::mem::size_of::<Tile4x256Q2K>(), changed_tiles(data, Tile4x256Q2K::for_gpu).into())
        }
        TiledMatrix::IQ4XS { data, .. } => {
            (GpuMatKind::IQ4XS, std::mem::size_of::<Tile4x256IQ4XS>(), changed_tiles(data, Tile4x256IQ4XS::for_gpu).into())
        }
        TiledMatrix::IQ2XXS { data, .. } => (GpuMatKind::IQ2XXS, 296, changed_tiles(data, Tile4x256IQ2XXS::for_gpu).into()),
        TiledMatrix::IQ2XS { data, .. } => (GpuMatKind::IQ2XS, 296, changed_tiles(data, Tile4x256IQ2XS::for_gpu).into()),
        TiledMatrix::IQ2S { data, .. } => (GpuMatKind::IQ2S, 328, changed_tiles(data, Tile4x256IQ2S::for_gpu).into()),
        TiledMatrix::IQ3XXS { data, .. } => (GpuMatKind::IQ3XXS, 424, changed_tiles(data, Tile4x256IQ3XXS::for_gpu).into()),
        TiledMatrix::IQ3S { data, .. } => (GpuMatKind::IQ3S, 456, changed_tiles(data, Tile4x256IQ3S::for_gpu).into()),
        TiledMatrix::Q8_0 { data, .. } => {
            (GpuMatKind::Q8_0, std::mem::size_of::<Tile4x256Q8_0>(), changed_tiles(data, Tile4x256Q8_0::for_gpu).into())
        }
        TiledMatrix::Q5_1 { data, offsets, .. } => {
            // The minimums, which the processor keeps apart and with 16 scales added, come after the scales.
            let mut out = Vec::with_capacity(data.len() + 64 * offsets.len());
            for (t, off) in tiles_from_bytes::<Tile4x256Q5_0>(data).iter().zip(offsets.iter()) {
                let half = |v: u16| v.to_le_bytes();
                out.extend(t.d_f16.iter().flatten().flat_map(|&d| half(d)));
                for (off, d) in off.iter().zip(&t.d_f16) {
                    out.extend(off.iter().zip(d).flat_map(|(&o, &d)| half(crate::gguf::f32_to_f16(o - 16.0 * crate::gguf::f16_to_f32(d)))));
                }
                out.extend(t.qs.iter().flatten().flatten().chain(t.qh.iter().flatten()));
            }
            (GpuMatKind::Q5_1, std::mem::size_of::<Tile4x256Q5_0>() + 64, out.into())
        }
        TiledMatrix::IQ4NL { data, .. } => (GpuMatKind::IQ4NL, std::mem::size_of::<Tile4x256IQ4NL>(), data.as_slice().into()),
        _ => return Err("IQ1 and unpacked IQ2/IQ3 tiles are not supported on GPU yet".to_string()),
    })
}

fn upload_tiled_matrix(api: &OpenClApi, ctx: ClContext, kernels: &GpuKernels, mat: &TiledMatrix, used: &mut usize) -> Result<GpuMatrix, String> {
    let (kind, tile_stride, bytes) = tiles_for_gpu(mat)?;
    if kernels.gemm[kind.index()].is_null() {
        return Err("no kernels were built for the format of a weight".to_string());
    }
    let buf = alloc_copy_bytes(api, ctx, &bytes, used)?;
    Ok(GpuMatrix { kind, rows: mat.rows(), bpr: mat.cols().div_ceil(256), tile_stride, buf })
}

unsafe fn build_program(api: &OpenClApi, ctx: ClContext, dev: ClDeviceId, src: &str, opts: &str) -> Result<ClProgram, String> {
    let mut err: ClInt = 0;
    let (src_ptr, src_len) = (src.as_ptr() as *const c_char, src.len());
    let program = (api.clCreateProgramWithSource)(ctx, 1, &src_ptr, &src_len, &mut err);
    if err != CL_SUCCESS || program.is_null() {
        return Err(format!("clCreateProgramWithSource failed: {err}"));
    }
    let opts = CString::new(opts).unwrap();
    let berr = (api.clBuildProgram)(program, 1, &dev, opts.as_ptr(), ptr::null(), ptr::null_mut());
    if berr == CL_SUCCESS {
        return Ok(program);
    }
    let mut log_len = 0usize;
    let _ = (api.clGetProgramBuildInfo)(program, dev, CL_PROGRAM_BUILD_LOG, 0, ptr::null_mut(), &mut log_len);
    let mut log = vec![0u8; log_len.max(1)];
    let _ = (api.clGetProgramBuildInfo)(program, dev, CL_PROGRAM_BUILD_LOG, log.len(), log.as_mut_ptr() as *mut c_void, ptr::null_mut());
    let _ = (api.clReleaseProgram)(program);
    Err(format!("OpenCL build failed ({berr}):\n{}", String::from_utf8_lossy(&log)))
}

/// `None` on cards of other makers and on NVIDIA cards older than the instruction (sm_61): there the program does not
/// build and the float kernels do the work. `BEEBIT_GPU_FLOAT=1` turns them off by hand.
unsafe fn dot_kernels(api: &OpenClApi, ctx: ClContext, dev: ClDeviceId, moe: bool, used: &[bool; N_KINDS]) -> Option<DotKernels> {
    if !query_device_string(api, dev, CL_DEVICE_VENDOR).contains("NVIDIA") || std::env::var_os("BEEBIT_GPU_FLOAT").is_some() {
        return None;
    }
    let mut src = format!("{DOT_HELPERS}{IQ_HELPERS}");
    for f in DOT_FORMATS.iter().filter(|f| used[f.kind]) {
        let (lut, halves) = (value_table(f.name).map_or(0, |t| t.len()).to_string(), usize::from(f.halves).to_string());
        let fill = |s: &str| {
            [("$NAME", f.name), ("$G", f.groups), ("$MIN", f.min), ("$SC", f.scale), ("$LUT", &lut), ("$HALVES", &halves), ("$D", f.d)]
                .into_iter()
                .fold(s.replace("$ARGS_ONE", &f.args.replace("$H", "h")).replace("$ARGS_MANY", &f.args.replace("$H", "wh[n]")), |s, (k, v)| s.replace(k, v))
        };
        src.push_str(&table_text(f.name));
        src.push_str(&fill(f.src));
        for toks in FEW_TOKENS {
            src.push_str(&fill(&all_tokens(DOT_SRC).replace("$TOKS", &toks.to_string())));
        }
        for toks in DOT_TOKENS {
            src.push_str(&fill(&all_tokens(DOT_MANY_SRC).replace("$TOKS", &toks.to_string())));
        }
        if moe {
            src.push_str(&fill(&by_expert(DOT_SRC).replace("$TOKS", "1")));
            src.push_str(&fill(&by_expert(DOT_MANY_SRC).replace("$TOKS", &EXPERT_TOKENS.to_string())));
        }
    }
    let program = build_program(api, ctx, dev, &src, "-cl-fast-relaxed-math").ok()?;
    let mut kernels = DotKernels { program, quant: ptr::null_mut(), few: [[ptr::null_mut(); 4]; N_KINDS], gemm: [[ptr::null_mut(); 2]; N_KINDS], expert: [[ptr::null_mut(); 2]; N_KINDS] };
    let make = |name: &str| {
        let mut err: ClInt = 0;
        let name = CString::new(name).unwrap();
        (api.clCreateKernel)(program, name.as_ptr(), &mut err)
    };
    kernels.quant = make("quant8");
    for DotFormat { kind, name, .. } in DOT_FORMATS.into_iter().filter(|f| used[f.kind]) {
        kernels.few[kind] = FEW_TOKENS.map(|toks| make(&format!("dotv{toks}_{name}")));
        kernels.gemm[kind] = DOT_TOKENS.map(|toks| make(&format!("dot{toks}_{name}")));
        if moe {
            kernels.expert[kind] = [make(&format!("dotv1_x_{name}")), make(&format!("dot{EXPERT_TOKENS}_x_{name}"))];
        }
    }
    Some(kernels)
}

/// `d`: size of a head.
unsafe fn gdn_kernels(api: &OpenClApi, ctx: ClContext, dev: ClDeviceId, d: usize) -> Result<GdnKernels, String> {
    let mut local = 0u64;
    let _ = (api.clGetDeviceInfo)(dev, CL_DEVICE_LOCAL_MEM_SIZE, 8, &mut local as *mut u64 as *mut c_void, ptr::null_mut());
    let rows = [64, 32, 16, 8, 4].into_iter().find(|r| d % r == 0 && (r * d * 4) as u64 <= local).ok_or("the card has too little local memory")?;
    let program = build_program(api, ctx, dev, GDN_SRC, "-cl-fast-relaxed-math")?;
    let make = |name: &str| {
        let mut err: ClInt = 0;
        let cname = CString::new(name).unwrap();
        let k = (api.clCreateKernel)(program, cname.as_ptr(), &mut err);
        if err == CL_SUCCESS && !k.is_null() { Ok(k) } else { Err(format!("clCreateKernel({name}) failed: {err}")) }
    };
    Ok(GdnKernels { program, conv: make("gdn_conv")?, keep: make("gdn_keep")?, delta: make("gdn_delta")?, out: make("gdn_out")?, rows })
}

unsafe fn attn_kernels(api: &OpenClApi, ctx: ClContext, dev: ClDeviceId, shape: HeadShape, windows: bool) -> Result<AttnKernels, String> {
    let (head_dim, gqa, kv8) = shape;
    let (mut local_mem, mut group) = (0u64, 0usize);
    let _ = (api.clGetDeviceInfo)(dev, CL_DEVICE_LOCAL_MEM_SIZE, 8, &mut local_mem as *mut u64 as *mut c_void, ptr::null_mut());
    let _ = (api.clGetDeviceInfo)(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, std::mem::size_of::<usize>(), &mut group as *mut usize as *mut c_void, ptr::null_mut());
    let attn_nq = attn_group_queries(head_dim, gqa, local_mem as usize);
    // Keys that a group of `attn_one` takes at a time.
    let local = |keys: usize| (keys * gqa * (head_dim + 4) + 8 * head_dim + 8) as u64;
    let keys = [32, 16, 8, 4, 2].into_iter().skip(usize::from(gqa > 4)).find(|&k| local(k) <= local_mem);
    let keys = keys.filter(|_| head_dim > 0 && head_dim % 32 == 0 && head_dim / 2 <= group);
    if head_dim > 256 && keys.is_none() {
        return Err(format!("the card has too little local memory for heads of {head_dim}"));
    }
    let mut src = format!("{KV_HELPERS}{ATTN_SRC}");
    if keys.is_some() {
        src.push_str(ATTN_ONE_SRC);
    }
    if attn_nq > 0 {
        src.push_str(ATTN_BATCH_SRC);
    }
    let opts = format!(
        "-cl-fast-relaxed-math -DHD={head_dim} -DNQ={attn_nq} -DGQ={gqa} -DKR={} -DKV8={} -DKV_SC={}u -DSWA={}",
        keys.unwrap_or(0),
        u8::from(kv8.is_some()),
        kv8.unwrap_or(0),
        u8::from(windows)
    );
    let program = build_program(api, ctx, dev, &src, &opts)?;
    let make = |name: &str, there: bool| {
        if !there {
            return Ok(ptr::null_mut());
        }
        let (mut err, cname) = (0, CString::new(name).unwrap());
        let k = (api.clCreateKernel)(program, cname.as_ptr(), &mut err);
        if err == CL_SUCCESS && !k.is_null() { Ok(k) } else { Err(format!("clCreateKernel({name}) failed: {err}")) }
    };
    Ok(AttnKernels {
        program,
        qk_rope_kv: make("qk_norm_rope_kv_store", true)?,
        gqa_attn: make("gqa_attention", true)?,
        attn_batch: make("attn_batch", attn_nq > 0)?,
        attn_one: make("attn_one", keys.is_some())?,
        attn_join: make("attn_join", keys.is_some())?,
        attn_nq,
    })
}

unsafe fn init_opencl_context(
    api: &OpenClApi,
    dev: ClDeviceId,
    shapes: &[HeadShape],
    windows: bool,
    moe: bool,
    used: &[bool; N_KINDS],
) -> Result<(ClContext, ClCommandQueue, ClProgram, GpuKernels), String> {
    let mut err: ClInt = 0;
    let ctx = (api.clCreateContext)(ptr::null(), 1, &dev, ptr::null(), ptr::null_mut(), &mut err);
    if err != CL_SUCCESS || ctx.is_null() {
        return Err(format!("clCreateContext failed: {err}"));
    }
    let queue = (api.clCreateCommandQueue)(ctx, dev, 0, &mut err);
    if err != CL_SUCCESS || queue.is_null() {
        let _ = (api.clReleaseContext)(ctx);
        return Err(format!("clCreateCommandQueue failed: {err}"));
    }

    let built = build_program(api, ctx, dev, &kernel_source(moe, used), "-cl-fast-relaxed-math")
        .and_then(|p| Ok((p, shapes.iter().map(|s| attn_kernels(api, ctx, dev, *s, windows)).collect::<Result<Vec<_>, _>>()?)));
    let (program, attn) = match built {
        Ok(p) => p,
        Err(e) => {
            let _ = (api.clReleaseCommandQueue)(queue);
            let _ = (api.clReleaseContext)(ctx);
            return Err(e);
        }
    };

    let make_k = |name: &str| -> Result<ClKernel, String> {
        let cname = CString::new(name).unwrap();
        let mut ke: ClInt = 0;
        let k = (api.clCreateKernel)(program, cname.as_ptr(), &mut ke);
        if ke != CL_SUCCESS || k.is_null() {
            return Err(format!("clCreateKernel({name}) failed: {ke}"));
        }
        Ok(k)
    };

    let (mut gemv, mut gemm) = ([ptr::null_mut(); N_KINDS], [ptr::null_mut(); N_KINDS]);
    for (i, (name, ..)) in GPU_FORMATS.iter().enumerate().filter(|(i, _)| used[*i]) {
        gemv[i] = make_k(&format!("gemv_tile4_{name}"))?;
        gemm[i] = make_k(&format!("gemm_{name}"))?;
    }
    let moe_kernels = if moe {
        let mut gemm = [ptr::null_mut(); N_KINDS];
        for (i, (k, (name, ..))) in gemm.iter_mut().zip(GPU_FORMATS).enumerate() {
            // No file has experts of three values.
            *k = if name == "i2s" || !used[i] { ptr::null_mut() } else { make_k(&format!("gemm_x_{name}"))? };
        }
        Some(MoeKernels {
            route_one: make_k("moe_route")?,
            route_many: make_k("gemm_f32")?,
            select: make_k("moe_select")?,
            group: make_k("moe_group")?,
            sum: make_k("moe_sum")?,
            add: make_k("add_into")?,
            scale: make_k("scale_by_score")?,
            gemm,
        })
    } else {
        None
    };
    let kernels = GpuKernels {
        dot: dot_kernels(api, ctx, dev, moe, used),
        moe: moe_kernels,
        rmsnorm: make_k("rmsnorm_batch")?,
        gemv,
        gemm,
        attn,
        act_mul: make_k("act_mul_batch")?,
        embed_q8: make_k("embed_lookup_q8_0")?,
        embed_q6: make_k("embed_lookup_q6")?,
        logits_q8: make_k("logits_q8_0")?,
        argmax: make_k("argmax")?,
    };
    // Only `enqueue_add_norm` reads it, and sets it.
    set_arg(api, kernels.rmsnorm, 10, &1.0f32);

    Ok((ctx, queue, program, kernels))
}

// ============================================================================
// PORTABLE OPENCL 1.2 GPU KERNELS (NVIDIA / AMD / INTEL, no extensions)
// ============================================================================

/// Weight formats of the card: name, 5th argument of the batch kernel, and `wt`, which opens values `4 * w ..` of
/// sub-block `s` (32 values) of row `r` of tile `t`.
const GPU_FORMATS: [(&str, &str, &str); N_KINDS] = [
    ("q4", "uint stride", r#"
    float d = vload_half(r, (const __global half*)t) * (float)t[16u + s * 4u + r];
    float m = vload_half(r, (const __global half*)(t + 8u)) * (float)t[48u + r * 8u + s];
    return NIB4(WORD(80u)) * d - m;"#),
    ("q4_0", "uint stride", r#"
    return (NIB4(WORD(64u)) - 8.0f) * vload_half(r, (const __global half*)(t + s * 8u));"#),
    ("q4_1", "uint stride", r#"
    return NIB4(WORD(128u)) * vload_half(r, (const __global half*)(t + s * 8u)) + vload_half(r, (const __global half*)(t + 64u + s * 8u));"#),
    ("q5_0", "uint stride", r#"
    return (NIB4(WORD(64u)) + BIT4(576u) - 16.0f) * vload_half(r, (const __global half*)(t + s * 8u));"#),
    ("q5k", "uint stride", r#"
    float d = vload_half(r, (const __global half*)t) * (float)t[16u + s * 4u + r];
    float m = vload_half(r, (const __global half*)(t + 8u)) * (float)t[48u + r * 8u + s];
    return (NIB4(WORD(80u)) + BIT4(592u)) * d - m;"#),
    ("i2s", "float scale", r#"
    uint v = ((const __global uint*)(t + (s >> 2) * 128u + r * 32u))[w] >> (6u - 2u * (s & 3u));
    return (convert_float4((uint4)(v, v >> 8, v >> 16, v >> 24) & 3u) - 1.0f) * scale;"#),
    ("q6", "uint stride", r#"
    uint lo = WORD(72u) >> (4u * (s & 1u));
    uint hi = ((const __global uint*)(t + 584u + (s >> 2) * 128u + r * 32u))[w] >> (2u * (s & 3u));
    float d = vload_half(r, (const __global half*)t) * (float)((const __global char*)t)[8u + (s * 2u + (w >> 2)) * 4u + r];
    uint4 v = ((uint4)(lo, lo >> 8, lo >> 16, lo >> 24) & 15u) | (((uint4)(hi, hi >> 8, hi >> 16, hi >> 24) & 3u) << 4);
    return (convert_float4(v) - 32.0f) * d;"#),
    ("q8", "uint stride", r#"
    float d = vload_half(r, (const __global half*)t) * (float)((const __global char*)t)[8u + (s * 2u + (w >> 2)) * 4u + r];
    return convert_float4(((const __global char4*)(t + 72u + s * 128u + r * 32u))[w]) * d;"#),
    ("q3k", "uint stride", r#"
    uint v = ((const __global uint*)(t + 72u + (s >> 2) * 128u + r * 32u))[w] >> (2u * (s & 3u));
    float d = vload_half(r, (const __global half*)t) * (float)((const __global char*)t)[8u + (s * 2u + (w >> 2)) * 4u + r];
    return (convert_float4((uint4)(v, v >> 8, v >> 16, v >> 24) & 3u) + 0.25f * BIT4(328u) - 4.0f) * d;"#),
    ("q2k", "uint stride", r#"
    uint v = ((const __global uint*)(t + 80u + (s >> 2) * 128u + r * 32u))[w] >> (2u * (s & 3u));
    uint c = t[16u + (s * 2u + (w >> 2)) * 4u + r];
    float d = vload_half(r, (const __global half*)t) * (float)(c & 15u);
    float m = vload_half(r, (const __global half*)(t + 8u)) * (float)(c >> 4);
    return convert_float4((uint4)(v, v >> 8, v >> 16, v >> 24) & 3u) * d - m;"#),
    ("iq4xs", "uint stride", r#"
    uint v = WORD(40u) >> (4u * (s & 1u));
    float d = vload_half(r, (const __global half*)t) * (float)((const __global char*)t)[8u + s * 4u + r];
    return (float4)(IQ4[v & 15u], IQ4[(v >> 8) & 15u], IQ4[(v >> 16) & 15u], IQ4[(v >> 24) & 15u]) * d;"#),
    ("iq2xxs", "uint stride", r#"
    uint l = w >> 1, at = (s >> 1) * 64u + r * 16u + (s & 1u) * 4u + l;
    uint g = t[48u + at], i = t[40u + at];
    uint c = (uint)T_iq2xxs[i] >> (8u * (w & 1u)), n = SIGNS_iq2xxs(g) >> (4u * (w & 1u));
    float d = vload_half(r, (const __global half*)t) * 0.125f * (float)SCALE_iq2xxs(t[8u + s * 4u + r], w >> 2);
    return convert_float4(as_char4(iq_signed(iq2_bytes((uint4)c), (uint4)n).s0)) * d;"#),
    ("iq2xs", "uint stride", r#"
    uint l = w >> 1, at = (s >> 1) * 64u + r * 16u + (s & 1u) * 4u + l;
    uint g = t[48u + at], i = t[40u + at] | (g >> 7) << 8;
    uint c = (uint)T_iq2xs[i] >> (8u * (w & 1u)), n = SIGNS_iq2xs(g) >> (4u * (w & 1u));
    float d = vload_half(r, (const __global half*)t) * 0.125f * (float)SCALE_iq2xs(t[8u + s * 4u + r], w >> 2);
    return convert_float4(as_char4(iq_signed(iq2_bytes((uint4)c), (uint4)n).s0)) * d;"#),
    ("iq2s", "uint stride", r#"
    uint l = w >> 1, at = (s >> 1) * 64u + r * 16u + (s & 1u) * 4u + l;
    uint g = t[48u + at], i = t[40u + at] | ((t[296u + (s >> 1) * 8u + r * 2u + (s & 1u)] >> (2u * l)) & 3u) << 8;
    uint c = (uint)T_iq2s[i] >> (8u * (w & 1u)), n = SIGNS_iq2s(g) >> (4u * (w & 1u));
    float d = vload_half(r, (const __global half*)t) * 0.125f * (float)SCALE_iq2s(t[8u + s * 4u + r], w >> 2);
    return convert_float4(as_char4(iq_signed(iq2_bytes((uint4)c), (uint4)n).s0)) * d;"#),
    ("iq3xxs", "uint stride", r#"
    uint i = t[40u + (s >> 1) * 64u + r * 16u + (s & 1u) * 8u + w];
    uint n = t[296u + (s >> 1) * 32u + r * 8u + (s & 1u) * 4u + (w >> 1)] >> (4u * (w & 1u));
    float d = vload_half(r, (const __global half*)t) * 0.25f * (float)t[8u + s * 4u + r];
    return convert_float4(as_char4(iq_signed(iq3xxs_bytes((uint4)(uint)T_iq3xxs[i]), (uint4)n).s0)) * d;"#),
    ("iq3s", "uint stride", r#"
    uint i = t[40u + (s >> 1) * 64u + r * 16u + (s & 1u) * 8u + w] | ((t[424u + (s >> 1) * 8u + r * 2u + (s & 1u)] >> w) & 1u) << 8;
    uint n = t[296u + (s >> 1) * 32u + r * 8u + (s & 1u) * 4u + (w >> 1)] >> (4u * (w & 1u));
    float d = vload_half(r, (const __global half*)t) * 1.0f * (float)t[8u + s * 4u + r];
    return convert_float4(as_char4(iq_signed(iq3s_bytes((uint4)(uint)T_iq3s[i]), (uint4)n).s0)) * d;"#),
    ("q8_0", "uint stride", r#"
    return convert_float4(((const __global char4*)(t + 64u + s * 128u + r * 32u))[w]) * vload_half(r, (const __global half*)(t + s * 8u));"#),
    ("q5_1", "uint stride", r#"
    return (NIB4(WORD(128u)) + BIT4(640u)) * vload_half(r, (const __global half*)(t + s * 8u)) + vload_half(r, (const __global half*)(t + 64u + s * 8u));"#),
    ("iq4nl", "uint stride", r#"
    uint v = WORD(64u) >> (4u * (s & 1u));
    return (float4)(IQ4[v & 15u], IQ4[(v >> 8) & 15u], IQ4[(v >> 16) & 15u], IQ4[(v >> 24) & 15u]) * vload_half(r, (const __global half*)(t + s * 8u));"#),
];

/// Opens places and signs of the `IQ2` and `IQ3` formats: codes to bytes, four values in a word.
const IQ_HELPERS: &str = r#"
// 2-bit codes 0, 1, 2 to 8, 25, 43
inline uint4 iq2_bytes(uint4 c) {
    c &= 255u;
    c = (c | (c << 12)) & 0x000F000Fu;
    c = (c | (c << 6)) & 0x03030303u;
    return 0x08080808u + c * 17u + ((c >> 1) & 0x01010101u);
}
inline uint4 iq3_codes(uint4 c) {
    c = (c | (c << 8)) & 0x00FF00FFu;
    return (c | (c << 4)) & 0x0F0F0F0Fu;
}
// codes 0..7 to 4, 12, ... 52, 62
inline uint4 iq3xxs_bytes(uint4 c) {
    c = iq3_codes(c);
    return 0x04040404u + c * 8u + (c & (c >> 1) & (c >> 2) & 0x01010101u) * 2u;
}
// codes 0..7 to 1, 3, ... 15
inline uint4 iq3s_bytes(uint4 c) { return iq3_codes(c) * 2u + 0x01010101u; }
// turns the sign of byte i where bit i of n is set; no byte is 0
inline uint4 iq_signed(uint4 v, uint4 n) {
    uint4 b = ((n & 15u) * 0x00204081u) & 0x01010101u;
    return (v ^ (b * 255u)) + b;
}
// 7 signs in every byte: the eighth makes the number of minuses even
inline uint iq_even(uint n) {
    n &= 0x7F7F7F7Fu;
    uint p = n ^ ((n >> 4) & 0x0F0F0F0Fu);
    p ^= p >> 2;
    p ^= p >> 1;
    return n | ((p & 0x01010101u) << 7);
}
#define SIGNS_iq2xxs(n) (n)
#define SIGNS_iq2xs(n) iq_even(n)
#define SIGNS_iq2s(n) (n)
#define SCALE_iq2xxs(b, h) (b)
#define SCALE_iq2xs(b, h) ((((b) >> (4u * (h))) & 15u) * 2u + 1u)
#define SCALE_iq2s(b, h) SCALE_iq2xs(b, h)
"#;

/// The value table of a format as the kernels keep it: for a byte of `IQ4_XS` two values, for a place of the `IQ2` tables
/// eight codes of 2 bits, for one of the `IQ3` tables four codes in 4 bits each. `None` for formats without a table.
fn value_table(name: &str) -> Option<Vec<u16>> {
    use crate::iq_tables::{IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID};
    let two = |g: &[u64]| g.iter().map(|g| (0..8).fold(0, |c, j| c | (g >> (8 * j) & 255) as u16 / 17 << (2 * j))).collect();
    let three = |g: &[u32], step: u16| g.iter().map(|g| (0..4).fold(0, |c, j| c | (((g >> (8 * j) & 255) as u16 / step).min(7)) << (4 * j))).collect();
    Some(match name {
        "iq4xs" => (0..256).map(|b| KVALUES_IQ4NL[b & 15] as u8 as u16 | (KVALUES_IQ4NL[b >> 4] as u8 as u16) << 8).collect(),
        "iq2xxs" => two(&IQ2XXS_GRID),
        "iq2xs" => two(&IQ2XS_GRID),
        "iq2s" => two(&IQ2S_GRID),
        "iq3xxs" => three(&IQ3XXS_GRID, 8),
        "iq3s" => three(&IQ3S_GRID, 2),
        _ => return None,
    })
}

fn table_text(name: &str) -> String {
    let Some(t) = value_table(name) else { return String::new() };
    let v: Vec<String> = t.iter().map(u16::to_string).collect();
    format!("__constant ushort T_{name}[{}] __attribute__((aligned(16))) = {{{}}};\n", t.len(), v.join(","))
}

/// Formats from this place in `GPU_FORMATS` on use `GEMV_SRC` for one token, those before it have their own kernel.
const FIRST_SHARED: usize = 8;

/// One token: 8 threads share a row, each takes 4 of every 32 values.
const GEMV_SRC: &str = r#"
__kernel void gemv_tile4_$NAME(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint stride,
    uint add_res
) {
    uint lid = get_local_id(0), w = lid & 7u, row = get_group_id(0) * 16u + (lid >> 3);
    __local float red[128];
    float acc = 0.0f;
    if (row < rows) {
        const __global uchar* t = tiles + (ulong)((row >> 2) * bpr) * (ulong)stride;
        for (uint b = 0; b < bpr; ++b, t += stride, x += 256)
            for (uint s = 0; s < 8u; ++s) acc += dot(wt_$NAME(t, row & 3u, s, w, 0.0f), vload4(0, x + s * 32u + w * 4u));
    }
    red[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (w == 0u && row < rows) {
        float v = 0.0f;
        for (uint i = 0; i < 8u; ++i) v += red[lid + i];
        out[row] = (add_res != 0u) ? out[row] + v : v;
    }
}
"#;

/// Queries that one group of `attn_batch` takes, 0 when the kernel cannot be used: they, 32 keys and the weights must fit
/// in local memory.
fn attn_group_queries(head_dim: usize, gqa: usize, local_mem: usize) -> usize {
    if head_dim == 0 || head_dim % 32 != 0 {
        return 0;
    }
    [64, 32, 16].into_iter().find(|nq| gqa <= *nq && nq * head_dim * 2 + 128 * head_dim + 160 * nq + 512 <= local_mem).unwrap_or(0)
}

/// Full text of the program: the fixed kernels, one batch kernel for each weight format, batch attention.
/// The past in the card's memory, `[pos][kv_dim]`: 16-bit floats or, with `KV8`, signed bytes and behind all `KV_SC` of
/// them one float for every 32 values, `value = byte * float` as in `quantize_kv_q8`. Places are counted in values.
const KV_HELPERS: &str = r#"
#if KV8
typedef char kv_t;
typedef uint4 kv_raw;
inline const __global float* kv_scales(const __global kv_t* kv) { return (const __global float*)(kv + KV_SC); }
inline float kv_read1(const __global kv_t* kv, uint at) { return (float)kv[at] * kv_scales(kv)[at >> 5]; }
inline float4 kv_read4(const __global kv_t* kv, uint at) {
    return convert_float4(((const __global char4*)kv)[at >> 2]) * kv_scales(kv)[at >> 5];
}
inline kv_raw kv_raw8(const __global kv_t* kv, uint at) {
    return (uint4)(((const __global uint2*)kv)[at >> 3], as_uint(kv_scales(kv)[at >> 5]), 0u);
}
inline float8 kv_open8(kv_raw v) { return convert_float8(as_char8(v.xy)) * as_float(v.z); }
// Puts a head of `v` into the past; all threads of the group come here.
inline void kv_store(__global kv_t* kv, uint at, const __local float* v, uint tid) {
    barrier(CLK_LOCAL_MEM_FENCE);
    float top = 0.0f;
    for (uint i = tid & ~31u, end = i + 32u; i < end; ++i) top = fmax(top, fabs(v[i]));
    float scale = top / 127.0f, inv = (scale > 1e-30f) ? 1.0f / scale : 0.0f;
    kv[at + tid] = convert_char(clamp(round(v[tid] * inv), -127.0f, 127.0f));
    if ((tid & 31u) == 0u) ((__global float*)(kv + KV_SC))[(at + tid) >> 5] = scale;
    barrier(CLK_LOCAL_MEM_FENCE);
}
#else
typedef half kv_t;
typedef ushort8 kv_raw;
inline float kv_read1(const __global kv_t* kv, uint at) { return vload_half(at, kv); }
inline float4 kv_read4(const __global kv_t* kv, uint at) { return vload_half4(at >> 2, kv); }
inline kv_raw kv_raw8(const __global kv_t* kv, uint at) { return ((const __global ushort8*)kv)[at >> 3]; }
inline float8 kv_open8(kv_raw v) { return vload_half8(0, (const half*)&v); }
#endif
"#;

fn kernel_source(moe: bool, used: &[bool; N_KINDS]) -> String {
    let mut src = OPENCL_KERNEL_SRC.to_string();
    src.push_str(GEMM_HELPERS);
    src.push_str(IQ_HELPERS);
    src.push_str(&format!("__constant float IQ4[16] = {{{}}};\n", KVALUES_IQ4NL.map(|v| format!("{v}.0f")).join(", ")));
    let router = moe.then_some(("f32", "uint stride", ROUTER_FORMAT));
    let formats = GPU_FORMATS.into_iter().enumerate().filter(|(k, _)| used[*k]).map(|(_, f)| f);
    for (name, arg, body) in formats.chain(router) {
        let stride = if name == "i2s" { "256u" } else { "stride" };
        let pass = if name == "i2s" { "scale" } else { "0.0f" };
        let fill = |s: &str| s.replace("$NAME", name).replace("$ARG", arg).replace("$STRIDE", stride).replace("$PASS", pass);
        src.push_str(&table_text(name));
        src.push_str(&fill(&GEMM_WEIGHT.replace("$BODY", body)));
        src.push_str(&fill(&all_tokens(GEMM_SRC)));
        if GPU_FORMATS[FIRST_SHARED..].iter().any(|f| f.0 == name) {
            src.push_str(&fill(GEMV_SRC));
        }
        if moe && !matches!(name, "i2s" | "f32") {
            src.push_str(&fill(&by_expert(GEMM_SRC)));
        }
    }
    if moe {
        src.push_str(&MOE_SRC.replace("$PER", &EXPERT_TOKENS.to_string()));
    }
    src
}

/// The matrix kernels exist twice: for a batch in its order, and for tokens grouped by expert. In the second kind a group
/// takes one task (`MoeBufs::tasks`), and the inputs of slot `i` are those of token `token_of[i]`.
fn all_tokens(src: &str) -> String {
    let src = ["$X", "$MORE", "$TASK_ONE", "$TASK"].into_iter().fold(src.to_string(), |s, w| s.replace(w, ""));
    format!("\n#undef TOK_AT\n#define TOK_AT(i) (i)\n{src}")
}

fn by_expert(src: &str) -> String {
    let src = src
        .replace("$X", "x_")
        .replace("$MORE", ",\n    const __global uint* token_of,\n    const __global uint* tasks")
        .replace("$TASK_ONE", r#"
    const __global uint* task = tasks + get_group_id(1) * 3u;
    uint from = token_of[task[1]] * bpr;
    tiles += (ulong)(task[0] * (rows >> 2) * bpr) * (ulong)stride;
    xq += from * 16u;
    xs += from;
    sums += from * 8u;
    out += task[1] * out_stride;"#)
        .replace("$TASK", r#"
    const __global uint* task = tasks + get_group_id(1) * 3u;
    if (task[2] == 0u) return;
    tok0 = task[1];
    b_cnt = tok0 + task[2];
    tiles += (ulong)(task[0] * (rows >> 2) * bpr) * (ulong)stride;"#);
    format!("\n#undef TOK_AT\n#define TOK_AT(i) token_of[i]\n{src}")
}

/// Router weights: `f32` in tiles of 4 rows x 256.
const ROUTER_FORMAT: &str = "\n    return vload4(0, (const __global float*)t + r * 256u + s * 32u + w * 4u);";

/// The steps of a mixture-of-experts layer around its matrices.
const MOE_SRC: &str = r#"
// Scores of the experts for a few tokens: one group for an expert and a token.
__kernel void moe_route(const __global float4* w, const __global float4* x, __global float* out, uint bpr) {
    uint lid = get_local_id(0), e = get_group_id(0), tok = get_group_id(1);
    __local float red[32];
    w += (e >> 2) * bpr * 256u + (e & 3u) * 64u;
    x += tok * bpr * 64u;
    float4 acc = (float4)0.0f;
    for (uint b = 0; b < bpr; ++b) {
        acc = fma(w[b * 256u + lid], x[b * 64u + lid], acc);
        acc = fma(w[b * 256u + lid + 32u], x[b * 64u + lid + 32u], acc);
    }
    red[lid] = (acc.s0 + acc.s1) + (acc.s2 + acc.s3);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0u) {
        float v = 0.0f;
        for (uint i = 0; i < 32u; ++i) v += red[i];
        out[tok * get_num_groups(0) + e] = v;
    }
}

// The best experts of a token and their weights, one group for a token. One or a few tokens need no sorting by
// expert, so their tasks are written here.
__kernel void moe_select(
    const __global float* logits,
    __global uint* chosen,
    __global float* weights,
    __global uint* token_of,
    __global uint* slot_of,
    __global uint* tasks,
    uint ne,
    uint k,
    uint renorm,
    uint sigmoid,
    uint single,
    float scale,
    const __global float* expert_scale,
    uint scaled
) {
    uint lid = get_local_id(0), tok = get_group_id(0);
    __local float p[256];
    __local float lv[64];
    __local uint li[64];
    float best[16];
    logits += tok * ne;
    float top = -3.4e38f;
    for (uint e = lid; e < ne; e += 64u) {
        float v = logits[e];
        p[e] = v;
        top = fmax(top, v);
    }
    lv[lid] = top;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint i = 0; i < 64u; ++i) top = fmax(top, lv[i]);
    barrier(CLK_LOCAL_MEM_FENCE);
    float sum = 0.0f;
    for (uint e = lid; e < ne; e += 64u) {
        p[e] = (sigmoid != 0u) ? 1.0f / (1.0f + exp(-p[e])) : exp(p[e] - top);
        sum += p[e];
    }
    lv[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    sum = 0.0f;
    for (uint i = 0; i < 64u; ++i) sum += lv[i];
    float inv = (sigmoid != 0u) ? 1.0f : 1.0f / sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    float got = 0.0f;
    for (uint j = 0; j < k; ++j) {
        float v = -1.0f;
        uint id = 0xFFFFu;
        for (uint e = lid; e < ne; e += 64u) if (p[e] > v) { v = p[e]; id = e; }
        lv[lid] = v;
        li[lid] = id;
        barrier(CLK_LOCAL_MEM_FENCE);
        v = lv[0];
        id = li[0];
        for (uint i = 1; i < 64u; ++i) if (lv[i] > v || (lv[i] == v && li[i] < id)) { v = lv[i]; id = li[i]; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if ((id & 63u) == lid) p[id] = -2.0f;
        best[j] = v * inv;
        got += v * inv;
        if (lid == 0u) {
            chosen[tok * k + j] = id;
            if (single != 0u) {
                uint slot = tok * k + j;
                token_of[slot] = tok;
                slot_of[slot] = slot;
                tasks[slot * 3u] = id;
                tasks[slot * 3u + 1u] = slot;
                tasks[slot * 3u + 2u] = 1u;
            }
        }
    }
    if (lid == 0u) {
        float f = (renorm != 0u) ? scale / fmax(got, 6.1035156e-5f) : scale;
        for (uint j = 0; j < k; ++j) weights[tok * k + j] = best[j] * f * ((scaled != 0u) ? expert_scale[chosen[tok * k + j]] : 1.0f);
    }
}

// Sorts the slots by expert, tokens in their order, and cuts them into tasks. One group.
__kernel void moe_group(
    const __global uint* chosen,
    __global uint* token_of,
    __global uint* slot_of,
    __global uint* tasks,
    uint ne,
    uint k,
    uint slots,
    uint max_tasks,
    __local uchar* ex
) {
    uint lid = get_local_id(0);
    __local uint cnt[256];
    __local uint first[256];
    __local uint task0[257];
    for (uint s = lid; s < slots; s += 128u) ex[s] = (uchar)chosen[s];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint e = lid; e < ne; e += 128u) {
        uint c = 0u;
        for (uint s = 0; s < slots; ++s) c += (ex[s] == (uchar)e) ? 1u : 0u;
        cnt[e] = c;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0u) {
        uint at = 0u, t = 0u;
        for (uint e = 0; e < ne; ++e) {
            first[e] = at;
            task0[e] = t;
            at += cnt[e];
            t += (cnt[e] + $PERu - 1u) / $PERu;
        }
        task0[ne] = t;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint e = lid; e < ne; e += 128u) {
        uint at = first[e], c = cnt[e];
        if (c == 0u) continue;
        for (uint s = 0; s < slots; ++s) if (ex[s] == (uchar)e) {
            token_of[at] = s / k;
            slot_of[s] = at++;
        }
        for (uint i = 0; i * $PERu < c; ++i) {
            __global uint* t = tasks + (task0[e] + i) * 3u;
            t[0] = e;
            t[1] = first[e] + i * $PERu;
            t[2] = min(c - i * $PERu, $PERu);
        }
    }
    for (uint t = lid; t < max_tasks; t += 128u) if (t >= task0[ne]) tasks[t * 3u + 2u] = 0u;
}

// The results of a token's experts times their weights, added to the hidden state.
__kernel void moe_sum(
    const __global float* y,
    const __global float* weights,
    const __global uint* slot_of,
    __global float* x,
    uint d,
    uint k,
    uint add
) {
    uint i = get_global_id(0), tok = get_global_id(1);
    if (i >= d) return;
    float acc = 0.0f;
    for (uint j = 0; j < k; ++j) acc = fma(weights[tok * k + j], y[slot_of[tok * k + j] * d + i], acc);
    x[tok * d + i] = (add != 0u) ? x[tok * d + i] + acc : acc;
}

// Multiplies the inputs of the last matrix of the shared expert by the sigmoid of the token's score.
__kernel void scale_by_score(
    __global float* h,
    const __global float* x,
    const __global float* w,
    uint d,
    uint d_pad,
    uint n,
    uint stride
) {
    uint lid = get_local_id(0), tok = get_group_id(1);
    __local float part[32];
    x += tok * d_pad;
    h += tok * stride;
    float s = 0.0f;
    for (uint i = lid; i < d; i += 32u) s = fma(x[i], w[i], s);
    part[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    s = 0.0f;
    for (uint i = 0u; i < 32u; ++i) s += part[i];
    s = 1.0f / (1.0f + exp(-s));
    for (uint i = lid; i < n; i += 32u) h[i] *= s;
}

__kernel void add_into(const __global float* y, __global float* x) {
    uint i = get_global_id(0);
    x[i] += y[i];
}
"#;

/// Gated DeltaNet: the steps of `gdn.rs` between its matrices.
const GDN_SRC: &str = r#"
// The convolution of a head's channels for one token, then SiLU; queries and keys (the first `normed` heads) get length 1.
__kernel void gdn_conv(
    const __global float* x,
    const __global float* state,
    const __global float* w,
    __global float* out,
    uint d,
    uint cd,
    uint hist,
    uint normed,
    uint fresh,
    float eps
) {
    uint lid = get_local_id(0), c0 = get_group_id(0) * d, t = get_global_id(1);
    __local float part[32];
    float sum = 0.0f;
    for (uint c = c0 + lid; c < c0 + d; c += 32u) {
        float s = 0.0f;
        for (uint j = 0u; j <= hist; ++j) {
            uint back = hist - j;
            float v = back <= t ? x[(t - back) * cd + c] : (fresh ? 0.0f : state[c * hist + hist + t - back]);
            s += v * w[j * cd + c];
        }
        s = s / (1.0f + exp(-s));
        out[t * cd + c] = s;
        sum += s * s;
    }
    if (get_group_id(0) >= normed) return;
    part[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    sum = eps;
    for (uint i = 0u; i < 32u; ++i) sum += part[i];
    sum = 1.0f / sqrt(sum);
    for (uint c = c0 + lid; c < c0 + d; c += 32u) out[t * cd + c] *= sum;
}

// Keeps the last inputs of every channel, oldest first.
__kernel void gdn_keep(const __global float* x, __global float* state, uint cd, uint hist, uint b, uint fresh) {
    uint c = get_global_id(0);
    __global float* s = state + c * hist;
    for (uint i = 0u; i < hist; ++i) {
        uint at = b + i;
        s[i] = at >= hist ? x[(at - hist) * cd + c] : (fresh ? 0.0f : s[at]);
    }
}

// One work item runs all tokens through one row of the state of a value head: the rows do not depend on each other.
__kernel void gdn_delta(
    const __global float* conv,
    const __global float* alpha,
    const __global float* beta,
    const __global float* dt,
    const __global float* a,
    __global float* state,
    __global float* out,
    uint d,
    uint nk,
    uint nv,
    uint b,
    uint first,
    uint fresh,
    __local float4* rows
) {
    uint gid = get_global_id(0), j = gid % d, h = gid / d, n = d >> 2;
    uint cd = (2u * nk + nv) * d;
    __local float4* r = rows + get_local_id(0) * n;
    __global float* s = state + first + gid * d;
    for (uint i = 0u; i < n; ++i) r[i] = fresh ? (float4)0.0f : vload4(i, s);
    float scale = 1.0f / sqrt((float)d);
    for (uint t = 0u; t < b; ++t) {
        const __global float* q = conv + t * cd + (h % nk) * d;
        const __global float* k = q + nk * d;
        float x = alpha[t * nv + h] + dt[h];
        float decay = exp((x > 20.0f ? x : log(1.0f + exp(x))) * a[h]);
        float rate = 1.0f / (1.0f + exp(-beta[t * nv + h]));
        float4 acc = (float4)0.0f;
        for (uint i = 0u; i < n; ++i) acc = fma(r[i] * decay, vload4(i, k), acc);
        float delta = (conv[t * cd + (2u * nk + h) * d + j] - ((acc.s0 + acc.s1) + (acc.s2 + acc.s3))) * rate;
        acc = (float4)0.0f;
        for (uint i = 0u; i < n; ++i) {
            r[i] = r[i] * decay + vload4(i, k) * delta;
            acc = fma(r[i], vload4(i, q), acc);
        }
        out[t * nv * d + gid] = ((acc.s0 + acc.s1) + (acc.s2 + acc.s3)) * scale;
    }
    for (uint i = 0u; i < n; ++i) vstore4(r[i], i, s);
}

// The norm of a value head, times the SiLU of its gate.
__kernel void gdn_out(__global float* o, const __global float* z, const __global float* w, uint d, uint vd, float eps) {
    uint lid = get_local_id(0), at = get_global_id(1) * vd + get_group_id(0) * d;
    __local float part[32];
    o += at;
    z += at;
    float sum = 0.0f;
    for (uint i = lid; i < d; i += 32u) sum += o[i] * o[i];
    part[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    sum = 0.0f;
    for (uint i = 0u; i < 32u; ++i) sum += part[i];
    sum = 1.0f / sqrt(sum / (float)d + eps);
    for (uint i = lid; i < d; i += 32u) o[i] *= sum * w[i] * (z[i] / (1.0f + exp(-z[i])));
}
"#;

const GEMM_HELPERS: &str = r#"
#define WORD(base) (((const __global uint*)(t + (base) + (s >> 1) * 128u + r * 32u))[w])
inline float4 nib4(uint v, uint s) {
    v >>= 4u * (s & 1u);
    return convert_float4((uint4)(v, v >> 8, v >> 16, v >> 24) & 15u);
}
#define NIB4(v) nib4(v, s)
// fifth bit of every value, times 16
inline float4 bit4(uint v, uint s) {
    v >>= s;
    return convert_float4(((uint4)(v, v >> 8, v >> 16, v >> 24) & 1u) << 4);
}
#define BIT4(base) bit4(((const __global uint*)(t + (base) + r * 32u))[w], s)
"#;

const GEMM_WEIGHT: &str = r#"
inline float4 wt_$NAME(const __global uchar* t, uint r, uint s, uint w, float scale) {$BODY
}
"#;

/// Weights (64 rows) times inputs (up to 64 tokens). Both are opened into local memory, 32 columns at a time, so a weight
/// is opened once for all tokens. Every thread sums 4 rows x 8 tokens.
const GEMM_SRC: &str = r#"
__kernel void gemm_$X$NAME(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    $ARG,
    uint b_cnt,
    uint add_res,
    uint out_stride$MORE
) {
    uint lid = get_local_id(0), threads = get_local_size(0);
    uint row0 = get_group_id(0) * 64u, tok0 = get_group_id(1) * 64u;$TASK
    uint rt = lid & 15u, ct = lid >> 4, toks = (threads >> 4) * 8u, cols = bpr * 256u;
    __local float4 la[32 * 16];
    __local float8 lb[32 * 8];
    float8 c0 = (float8)0.0f, c1 = (float8)0.0f, c2 = (float8)0.0f, c3 = (float8)0.0f;

    for (uint b = 0; b < bpr; ++b) for (uint s = 0; s < 8u; ++s) {
        __local float* o = (__local float*)la;
        for (uint id = lid; id < 512u; id += threads) {
            uint i = id >> 3, w = id & 7u, row = row0 + i;
            float4 v = (float4)0.0f;
            if (row < rows) v = wt_$NAME(tiles + (ulong)((row >> 2) * bpr + b) * (ulong)$STRIDE, row & 3u, s, w, $PASS);
            o[(w * 4u) * 64u + i] = v.s0;
            o[(w * 4u + 1u) * 64u + i] = v.s1;
            o[(w * 4u + 2u) * 64u + i] = v.s2;
            o[(w * 4u + 3u) * 64u + i] = v.s3;
        }
        o = (__local float*)lb;
        for (uint id = lid; id < toks * 8u; id += threads) {
            uint i = id >> 3, w = id & 7u;
            float4 v = (float4)0.0f;
            if (tok0 + i < b_cnt) v = vload4(0, x + TOK_AT(tok0 + i) * cols + b * 256u + s * 32u + w * 4u);
            o[(w * 4u) * 64u + i] = v.s0;
            o[(w * 4u + 1u) * 64u + i] = v.s1;
            o[(w * 4u + 2u) * 64u + i] = v.s2;
            o[(w * 4u + 3u) * 64u + i] = v.s3;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0; k < 32u; ++k) {
            float4 a = la[k * 16u + rt];
            float8 v = lb[k * 8u + ct];
            c0 = fma((float8)a.s0, v, c0);
            c1 = fma((float8)a.s1, v, c1);
            c2 = fma((float8)a.s2, v, c2);
            c3 = fma((float8)a.s3, v, c3);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float c[4][8];
    vstore8(c0, 0, c[0]);
    vstore8(c1, 0, c[1]);
    vstore8(c2, 0, c[2]);
    vstore8(c3, 0, c[3]);
    for (uint j = 0; j < 8u; ++j) for (uint i = 0; i < 4u; ++i) {
        uint row = row0 + rt * 4u + i, tok = tok0 + ct * 8u + j;
        if (row < rows && tok < b_cnt) {
            __global float* p = out + tok * out_stride + row;
            *p = (add_res != 0u) ? *p + c[i][j] : c[i][j];
        }
    }
}
"#;

/// Norms, turns and stores the queries, keys and values of new tokens; and attention in its simple form, for heads up to 256.
const ATTN_SRC: &str = r#"
// Threads of a group, and the values of a head that a thread takes: one, or two of a head of 512.
#define WG (HD < 256 ? HD : 256)
#define EACH(i, n) for (uint i = tid; i < (n); i += WG)
inline float group_sum(__local float* s, float v, uint tid) {
    s[tid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint h = WG >> 1; h > 0u; h >>= 1) {
        if (tid < h) s[tid] += s[tid + h];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    return s[0];
}

__kernel void qk_norm_rope_kv_store(
    __global float* q,
    __global float* k,
    const __global float* v,
    const __global float* q_norm,
    const __global float* k_norm,
    const __global float* q_bias,
    const __global float* k_bias,
    const __global float* v_bias,
    const __global float* rope_cos,
    const __global float* rope_sin,
    __global kv_t* kv_k,
    __global kv_t* kv_v,
    uint num_heads,
    uint num_kv_heads,
    uint hd,
    uint start_pos,
    uint b_cnt,
    float eps,
    uint has_q_norm,
    uint has_k_norm,
    uint has_q_bias,
    uint has_k_bias,
    uint has_v_bias,
    uint is_norm_rope,
    uint n_rot,
    float temp_scale,
    uint temp_floor,
    uint v_norm
) {
    uint h_task = get_group_id(0);
    uint bi     = get_global_id(1);
    uint tid    = get_local_id(0);
    if (bi >= b_cnt || tid >= hd) return;

    __local float hbuf[HD];
    __local float smem[WG];
#if KV8
    __local float rows[HD];
#endif

    uint pos = start_pos + bi;
    // Some models turn only the first values of a head, and some make the queries larger at far places.
    uint half_rot = n_rot >> 1;
    const __global float* cos_p = rope_cos + pos * half_rot;
    const __global float* sin_p = rope_sin + pos * half_rot;
    float temp = (temp_floor != 0u) ? 1.0f + temp_scale * log(1.0f + (float)(pos / temp_floor)) : 1.0f;

    if (h_task < num_heads) {
        uint off = bi * (num_heads * hd) + h_task * hd;
        float ss = 0.0f;
        EACH(i, HD) {
            float val = q[off + i];
            if (has_q_bias != 0u) val += q_bias[h_task * hd + i];
            hbuf[i] = val;
            ss += val * val;
        }
        if (has_q_norm != 0u) {
            float inv = rsqrt(group_sum(smem, ss, tid) / (float)hd + eps);
            EACH(i, HD) hbuf[i] = hbuf[i] * inv * q_norm[i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        EACH(i, half_rot) {
            float c = cos_p[i], s = sin_p[i];
            if (is_norm_rope != 0u) {
                float x0 = hbuf[2u * i], x1 = hbuf[2u * i + 1u];
                q[off + 2u * i]      = (x0 * c - x1 * s) * temp;
                q[off + 2u * i + 1u] = (x0 * s + x1 * c) * temp;
            } else {
                float x0 = hbuf[i], x1 = hbuf[i + half_rot];
                q[off + i]            = (x0 * c - x1 * s) * temp;
                q[off + i + half_rot] = (x0 * s + x1 * c) * temp;
            }
        }
        EACH(i, HD) if (i >= n_rot) q[off + i] = hbuf[i] * temp;
    } else {
        uint hkv = h_task - num_heads;
        uint kv_dim = num_kv_heads * hd;
        uint src_off = bi * kv_dim + hkv * hd;
        uint dst_off = pos * kv_dim + hkv * hd;

        float inv = 1.0f, ss = 0.0f;
        EACH(i, HD) {
            float val = v[src_off + i];
            if (has_v_bias != 0u) val += v_bias[hkv * hd + i];
            hbuf[i] = val;
            ss += val * val;
        }
        if (v_norm != 0u) inv = rsqrt(group_sum(smem, ss, tid) / (float)hd + eps);
#if KV8
        EACH(i, HD) rows[i] = hbuf[i] * inv;
        EACH(i, HD) kv_store(kv_v, dst_off, rows, i);
#define PUT_K(x, i) rows[i] = x
#else
        EACH(i, HD) vstore_half(hbuf[i] * inv, dst_off + i, kv_v);
#define PUT_K(x, i) vstore_half(x, dst_off + (i), kv_k)
#endif

        ss = 0.0f;
        EACH(i, HD) {
            float val = k[src_off + i];
            if (has_k_bias != 0u) val += k_bias[hkv * hd + i];
            hbuf[i] = val;
            ss += val * val;
        }
        if (has_k_norm != 0u) {
            inv = rsqrt(group_sum(smem, ss, tid) / (float)hd + eps);
            EACH(i, HD) hbuf[i] = hbuf[i] * inv * k_norm[i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        EACH(i, half_rot) {
            float c = cos_p[i], s = sin_p[i];
            if (is_norm_rope != 0u) {
                float x0 = hbuf[2u * i], x1 = hbuf[2u * i + 1u];
                PUT_K(x0 * c - x1 * s, 2u * i);
                PUT_K(x0 * s + x1 * c, 2u * i + 1u);
            } else {
                float x0 = hbuf[i], x1 = hbuf[i + half_rot];
                PUT_K(x0 * c - x1 * s, i);
                PUT_K(x0 * s + x1 * c, i + half_rot);
            }
        }
        EACH(i, HD) if (i >= n_rot) PUT_K(hbuf[i], i);
#if KV8
        EACH(i, HD) kv_store(kv_k, dst_off, rows, i);
#endif
    }
}

__kernel void gqa_attention(
    const __global float* q,
    const __global kv_t* kv_k,
    const __global kv_t* kv_v,
    __global float* out,
    uint num_heads,
    uint kv_dim,
    uint hd,
    uint gqa_mul,
    uint start_pos,
    float inv_sqrt_hd,
    uint out_stride,
    uint window
) {
    uint hq  = get_group_id(0);
    uint bi  = get_global_id(1);
    uint tid = get_local_id(0);
    if (tid >= hd) return;

    uint hkv = hq / gqa_mul;
    uint seq_len = start_pos + bi + 1u;
    uint q_dim = num_heads * hd;
    uint q_off = bi * q_dim + hq * hd;

    float q_val = q[q_off + tid];
    float o_val = 0.0f;
    float max_score = -3.402823466e+38f;
    float sum_exp = 0.0f;

    __local float smem[256];
    uint kv_head_off = hkv * hd;

    uint begin = (seq_len > window) ? seq_len - window : 0u;
    for (uint t = begin; t < seq_len; ++t) {
        uint kv_off = t * kv_dim + kv_head_off;
        float k_val = kv_read1(kv_k, kv_off + tid);
        smem[tid] = q_val * k_val;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = hd >> 1; s > 0u; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float score = smem[0] * inv_sqrt_hd;
        barrier(CLK_LOCAL_MEM_FENCE);
        float v_val = kv_read1(kv_v, kv_off + tid);
        if (t == begin) {
            max_score = score;
            sum_exp = 1.0f;
            o_val = v_val;
        } else if (score > max_score) {
            float rescale = exp(max_score - score);
            o_val = fma(o_val, rescale, v_val);
            sum_exp = fma(sum_exp, rescale, 1.0f);
            max_score = score;
        } else {
            float w = exp(score - max_score);
            sum_exp += w;
            o_val = fma(w, v_val, o_val);
        }
    }
    out[bi * out_stride + hq * hd + tid] = o_val / sum_exp;
    if (hq == 0u) {
        for (uint z = q_dim + tid; z < out_stride; z += hd) {
            out[bi * out_stride + z] = 0.0f;
        }
    }
}
"#;

/// Attention for one token. A group takes one head of the past with all `GQ` queries that share it, so the past is read
/// once, and one stretch of it (`seg`); `attn_join` puts the stretches together. In a group half of the threads take half
/// of the `KR` keys, the rest the other half; a thread keeps to its 4 values of the head.
const ATTN_ONE_SRC: &str = r#"
#define HD4 (HD / 4)
__kernel __attribute__((reqd_work_group_size(HD / 2, 1, 1))) void attn_one(
    const __global float* q,
    const __global kv_t* kv_k,
    const __global kv_t* kv_v,
    __global float* parts,
    uint num_heads,
    uint kv_dim,
    uint end,
    uint seg_keys,
    float inv_sqrt_hd,
    uint first,
    uint window
) {
    uint lid = get_local_id(0), hkv = get_group_id(0), seg = get_global_id(1), tok = get_global_id(2);
    uint w = lid % HD4, side = lid / HD4, q_dim = num_heads * HD;
    // Every token sees one key more than the one before.
    end += tok;
    uint begin = (end > window) ? end - window : 0u;
    q += (first + tok) * q_dim;
    parts += tok * get_global_size(1) * (q_dim + 2u * num_heads);
    __local float part[KR * GQ][HD4];
    __local float ls[KR * GQ];
    __local float4 la[2 * HD4];
    __local float lsum[2];
    uint at = hkv * HD + w * 4u;
    float4 qv[GQ], acc[GQ];
    float best[GQ], sum[GQ];
    for (uint g = 0; g < GQ; ++g) {
        qv[g] = vload4(0, q + (hkv * GQ + g) * HD + w * 4u) * inv_sqrt_hd;
        acc[g] = (float4)0.0f;
        best[g] = -1e30f;
        sum[g] = 0.0f;
    }
    uint stop = min(end, begin + (seg + 1u) * seg_keys);
    for (uint t0 = begin + seg * seg_keys; t0 < stop; t0 += KR) {
        uint n = min((uint)KR, stop - t0), from = side * (KR / 2), to = min(from + KR / 2, n);
        for (uint i = from; i < to; ++i) {
            float4 x = kv_read4(kv_k, (t0 + i) * kv_dim + at);
            for (uint g = 0; g < GQ; ++g) part[i * GQ + g][w] = dot(qv[g], x);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint i = lid; i < n * GQ; i += HD / 2) {
            float s = 0.0f;
            for (uint j = 0; j < HD4; ++j) s += part[i][j];
            ls[i] = s;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint g = 0; g < GQ; ++g) {
            float top = best[g];
            for (uint i = 0; i < n; ++i) top = fmax(top, ls[i * GQ + g]);
            float keep = exp(best[g] - top);
            best[g] = top;
            sum[g] *= keep;
            acc[g] *= keep;
        }
        for (uint i = from; i < to; ++i) {
            float4 x = kv_read4(kv_v, (t0 + i) * kv_dim + at);
            for (uint g = 0; g < GQ; ++g) {
                float e = exp(ls[i * GQ + g] - best[g]);
                sum[g] += e;
                acc[g] += e * x;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    // A stretch: the values of all heads, then the best score and the sum of the weights of every head.
    __global float* o = parts + seg * (q_dim + 2u * num_heads);
    for (uint g = 0; g < GQ; ++g) {
        uint hq = hkv * GQ + g;
        la[lid] = acc[g];
        if (w == 0u) lsum[side] = sum[g];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (side == 0u) vstore4(la[w] + la[w + HD4], 0, o + hq * HD + w * 4u);
        if (lid == 0u) {
            o[q_dim + hq * 2u] = best[g];
            o[q_dim + hq * 2u + 1u] = lsum[0] + lsum[1];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void attn_join(const __global float* parts, __global float* out, uint num_heads, uint segs, uint out_stride, uint first) {
    uint i = get_global_id(0), q_dim = num_heads * HD, hq = i / HD, step = q_dim + 2u * num_heads;
    if (i >= out_stride) return;
    parts += get_global_id(1) * segs * step;
    out += (first + get_global_id(1)) * out_stride;
    float top = -1e30f, sum = 0.0f, acc = 0.0f;
    if (i < q_dim) {
        const __global float* s = parts + q_dim + hq * 2u;
        for (uint j = 0; j < segs; ++j) top = fmax(top, s[j * step]);
        for (uint j = 0; j < segs; ++j) {
            float e = exp(s[j * step] - top);
            sum += e * s[j * step + 1u];
            acc += e * parts[j * step + i];
        }
        acc /= sum;
    }
    out[i] = acc;
}
"#;

/// The past is cut in stretches of 128 keys or more, 16 at most.
const ATTN_SEGS: usize = 16;

fn attn_stretch(end: usize) -> (usize, usize) {
    let keys = end.div_ceil(ATTN_SEGS).next_multiple_of(32).max(128);
    (keys, end.div_ceil(keys))
}

/// Attention for many tokens. A group takes one head of the past and `NQ` queries: `NT` tokens of each of the `GQ` heads
/// that share it. 32 keys at a time go into local memory; their values are asked for in the same breath, so the card waits
/// for its memory once. A thread scores 4 queries against 4 keys, then adds the values to `HD / 8` columns of the 4
/// queries with a running softmax. `HD` is the head size, a multiple of 32.
const ATTN_BATCH_SRC: &str = r#"
#define QT (NQ / 4)
#define HD4 (HD / 4)
#define NT (NQ / GQ)
#define TH (2 * NQ)
// 8 values of the past in one read
#define READS (32 * (HD / 8) / TH)
#if SWA
#define SEEN(k) (((int4)(k) <= last) & ((int4)(k) > last - (int)window))
#else
#define SEEN(k) ((int4)(k) <= last)
#endif
inline float4 open4(ushort4 v) { return vload_half4(0, (const half*)&v); }
__kernel __attribute__((reqd_work_group_size(TH, 1, 1))) void attn_batch(
    const __global float* q,
    const __global kv_t* kv_k,
    const __global kv_t* kv_v,
    __global float* out,
    uint num_heads,
    uint kv_dim,
    uint start_pos,
    float inv_sqrt_hd,
    uint out_stride,
    uint b_cnt,
    uint window
) {
    uint lid = get_local_id(0), hkv = get_group_id(0), tok0 = get_group_id(1) * NT;
    uint qt = lid % QT, kt = lid / QT;
    uint q_dim = num_heads * HD;
    __local ushort4 lq[HD * QT];
    __local float4 lk[HD * 8];
    __local float4 lw[32 * QT];
    __local float4 lt[8 * QT];

    for (uint id = lid; id < NQ * HD4; id += TH) {
        uint u = id / HD4, w = id % HD4, g = u / NT, tok = tok0 + u % NT;
        float4 v = (float4)0.0f;
        if (g < GQ && tok < b_cnt) v = vload4(0, q + tok * q_dim + (hkv * GQ + g) * HD + w * 4u) * inv_sqrt_hd;
        __local half* o = (__local half*)lq;
        vstore_half(v.s0, (w * 4u) * NQ + u, o);
        vstore_half(v.s1, (w * 4u + 1u) * NQ + u, o);
        vstore_half(v.s2, (w * 4u + 2u) * NQ + u, o);
        vstore_half(v.s3, (w * 4u + 3u) * NQ + u, o);
    }
    // The last key each of the 4 queries may see.
    int4 last;
    last.s0 = (int)(start_pos + tok0 + (qt * 4u) % NT);
    last.s1 = (int)(start_pos + tok0 + (qt * 4u + 1u) % NT);
    last.s2 = (int)(start_pos + tok0 + (qt * 4u + 2u) % NT);
    last.s3 = (int)(start_pos + tok0 + (qt * 4u + 3u) % NT);
    float4 acc[4][HD / 32];
    for (uint i = 0; i < 4u; ++i) for (uint j = 0; j < HD / 32; ++j) acc[i][j] = (float4)0.0f;
    float4 best = (float4)-1e30f, sum = (float4)0.0f;
    uint end = start_pos + min(tok0 + NT, b_cnt), begin = 0u;
#if SWA
    if (start_pos + tok0 + 1u > window) begin = start_pos + tok0 + 1u - window;
#endif

    for (uint t0 = begin; t0 < end; t0 += 32u) {
        kv_raw rk[READS], rv[READS];
        #pragma unroll
        for (uint n = 0; n < READS; ++n) {
            uint id = lid + n * TH;
            uint at = min(t0 + id / (HD / 8), end - 1u) * kv_dim + hkv * HD + id % (HD / 8) * 8u;
            rk[n] = kv_raw8(kv_k, at);
            rv[n] = kv_raw8(kv_v, at);
        }
        #pragma unroll
        for (uint n = 0; n < READS; ++n) {
            uint id = lid + n * TH, i = id / (HD / 8);
            __local float* o = (__local float*)lk + (id % (HD / 8)) * 256u + i;
            float8 v = kv_open8(rk[n]);
            o[0] = v.s0;
            o[32] = v.s1;
            o[64] = v.s2;
            o[96] = v.s3;
            o[128] = v.s4;
            o[160] = v.s5;
            o[192] = v.s6;
            o[224] = v.s7;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float4 s0 = (float4)0.0f, s1 = (float4)0.0f, s2 = (float4)0.0f, s3 = (float4)0.0f;
        for (uint d = 0; d < HD; ++d) {
            float4 a = open4(lq[d * QT + qt]), k = lk[d * 8u + kt];
            s0 = fma(a, (float4)k.s0, s0);
            s1 = fma(a, (float4)k.s1, s1);
            s2 = fma(a, (float4)k.s2, s2);
            s3 = fma(a, (float4)k.s3, s3);
        }
        int key = (int)(t0 + kt * 4u);
        s0 = select((float4)-1e30f, s0, SEEN(key));
        s1 = select((float4)-1e30f, s1, SEEN(key + 1));
        s2 = select((float4)-1e30f, s2, SEEN(key + 2));
        s3 = select((float4)-1e30f, s3, SEEN(key + 3));
        lt[lid] = fmax(fmax(s0, s1), fmax(s2, s3));
        barrier(CLK_LOCAL_MEM_FENCE);
        float4 top = best;
        for (uint i = 0; i < 8u; ++i) top = fmax(top, lt[i * QT + qt]);
        float4 keep = exp(best - top);
        best = top;
        s0 = exp(s0 - top);
        s1 = exp(s1 - top);
        s2 = exp(s2 - top);
        s3 = exp(s3 - top);
        sum = sum * keep + (s0 + s1) + (s2 + s3);
        lw[(kt * 4u) * QT + qt] = s0;
        lw[(kt * 4u + 1u) * QT + qt] = s1;
        lw[(kt * 4u + 2u) * QT + qt] = s2;
        lw[(kt * 4u + 3u) * QT + qt] = s3;
        #pragma unroll
        for (uint n = 0; n < READS; ++n) ((__local float8*)lk)[lid + n * TH] = kv_open8(rv[n]);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint j = 0; j < HD / 32; ++j) {
            acc[0][j] *= keep.s0;
            acc[1][j] *= keep.s1;
            acc[2][j] *= keep.s2;
            acc[3][j] *= keep.s3;
        }
        for (uint i = 0; i < 32u; ++i) {
            float4 w = lw[i * QT + qt];
            for (uint j = 0; j < HD / 32; ++j) {
                float4 v = lk[i * HD4 + kt * (HD / 32) + j];
                acc[0][j] = fma((float4)w.s0, v, acc[0][j]);
                acc[1][j] = fma((float4)w.s1, v, acc[1][j]);
                acc[2][j] = fma((float4)w.s2, v, acc[2][j]);
                acc[3][j] = fma((float4)w.s3, v, acc[3][j]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    lt[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    sum = (float4)0.0f;
    for (uint i = 0; i < 8u; ++i) sum += lt[i * QT + qt];
    float inv[4];
    vstore4(1.0f / sum, 0, inv);
    for (uint i = 0; i < 4u; ++i) {
        uint u = qt * 4u + i, g = u / NT, tok = tok0 + u % NT;
        if (g >= GQ || tok >= b_cnt) continue;
        __global float* o = out + tok * out_stride + (hkv * GQ + g) * HD + kt * (HD / 8);
        for (uint j = 0; j < HD / 32; ++j) vstore4(acc[i][j] * inv[i], j, o);
    }
    if (hkv == 0u && lid < NT && tok0 + lid < b_cnt) {
        for (uint z = q_dim; z < out_stride; ++z) out[(tok0 + lid) * out_stride + z] = 0.0f;
    }
}
"#;

/// A format of `DOT_SRC`. `raw` reads half `h` (16 values of each) of sub-blocks `2 * p` and `2 * p + 1`, `opened` makes
/// signed bytes of it, `sq` is a whole-number scale. Reading and opening are apart so that nobody waits for a read before
/// its values are needed.
#[derive(Clone, Copy)]
struct DotFormat {
    /// Place in `GPU_FORMATS`.
    kind: usize,
    name: &'static str,
    /// Scales in a sub-block of 32 values.
    groups: &'static str,
    /// Both scales of 32 values are in one byte, as `s` of `2s + 1`.
    halves: bool,
    /// Minimums, 0: none, 1: one for 32 values, 2: one for 16 values, in the upper half of the scale's byte.
    min: &'static str,
    /// Type of four stored scales.
    scale: &'static str,
    /// Factor of `d`.
    d: &'static str,
    /// More arguments of `opened`: `$H` is the half, `tab` the value table in local memory.
    args: &'static str,
    src: &'static str,
}

const DOT_FORMAT: DotFormat =
    DotFormat { kind: 0, name: "", groups: "1u", halves: false, min: "0", scale: "uchar4", d: "1.0f", args: "", src: "" };

const DOT_FORMATS: [DotFormat; 12] = [
    DotFormat { kind: 0, name: "q4", groups: "1u", min: "1", src: r#"
inline uint8 raw_q4(const __global uchar* t, uint r, uint p, uint h) {
    return (uint8)(((const __global uint4*)(t + 80u + p * 128u + r * 32u))[h], (uint4)0u);
}
inline uint8 opened_q4(uint8 v, uint p) { return (uint8)(v.lo, v.lo >> 4) & 0x0F0F0F0Fu; }
inline int sq_q4(const __global uchar* t, uint r, uint s, uint h) { return t[16u + s * 4u + r]; }"#, ..DOT_FORMAT },
    DotFormat { kind: 4, name: "q5k", groups: "1u", min: "1", src: r#"
inline uint8 raw_q5k(const __global uchar* t, uint r, uint p, uint h) {
    return (uint8)(((const __global uint4*)(t + 80u + p * 128u + r * 32u))[h], ((const __global uint4*)(t + 592u + r * 32u))[h]);
}
inline uint8 opened_q5k(uint8 v, uint p) {
    uint4 b = v.hi >> (2u * p);
    return ((uint8)(v.lo, v.lo >> 4) & 0x0F0F0F0Fu) | (((uint8)(b, b >> 1) & 0x01010101u) << 4);
}
inline int sq_q5k(const __global uchar* t, uint r, uint s, uint h) { return t[16u + s * 4u + r]; }"#, ..DOT_FORMAT },
    DotFormat { kind: 6, name: "q6", groups: "2u", scale: "char4", src: r#"
inline uint8 raw_q6(const __global uchar* t, uint r, uint p, uint h) {
    const __global uint2* a = (const __global uint2*)(t + 72u + p * 128u + r * 32u) + h * 2u;
    const __global uint2* c = (const __global uint2*)(t + 584u + (p >> 1) * 128u + r * 32u) + h * 2u;
    return (uint8)(a[0], a[1], c[0], c[1]);
}
inline uint8 opened_q6(uint8 v, uint p) {
    uint4 b = v.hi >> (4u * (p & 1u));
    uint8 q = ((uint8)(v.lo, v.lo >> 4) & 0x0F0F0F0Fu) | (((uint8)(b, b >> 2) & 0x03030303u) << 4);
    // minus 32 in every byte: turn bit 5 over and copy it to bits 6 and 7
    q ^= 0x20202020u;
    uint8 top = q & 0x20202020u;
    return q | (top << 1) | (top << 2);
}
inline int sq_q6(const __global uchar* t, uint r, uint s, uint h) { return ((const __global char*)t)[8u + (s * 2u + h) * 4u + r]; }"#, ..DOT_FORMAT },
    DotFormat { kind: 7, name: "q8", groups: "2u", scale: "char4", src: r#"
inline uint8 raw_q8(const __global uchar* t, uint r, uint p, uint h) {
    const __global uint2* v = (const __global uint2*)(t + 72u + p * 256u + r * 32u) + h * 2u;
    return (uint8)(v[0], v[1], v[16], v[17]);
}
inline uint8 opened_q8(uint8 v, uint p) { return v; }
inline int sq_q8(const __global uchar* t, uint r, uint s, uint h) { return ((const __global char*)t)[8u + (s * 2u + h) * 4u + r]; }"#, ..DOT_FORMAT },
    DotFormat { kind: 8, name: "q3k", groups: "2u", scale: "char4", src: r#"
inline uint8 raw_q3k(const __global uchar* t, uint r, uint p, uint h) {
    const __global uint2* a = (const __global uint2*)(t + 72u + (p >> 1) * 128u + r * 32u) + h * 2u;
    const __global uint2* c = (const __global uint2*)(t + 328u + r * 32u) + h * 2u;
    return (uint8)(a[0], a[1], c[0], c[1]);
}
inline uint8 opened_q3k(uint8 v, uint p) {
    uint4 a = v.lo >> (4u * (p & 1u)), b = v.hi >> (2u * p);
    uint8 q = ((uint8)(a, a >> 2) & 0x03030303u) | (((uint8)(b, b >> 1) & 0x01010101u) << 2);
    // minus 4 in every byte; the top bit keeps the bytes apart
    return ((q | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
}
inline int sq_q3k(const __global uchar* t, uint r, uint s, uint h) { return ((const __global char*)t)[8u + (s * 2u + h) * 4u + r]; }"#, ..DOT_FORMAT },
    DotFormat { kind: 9, name: "q2k", groups: "2u", min: "2", src: r#"
inline uint8 raw_q2k(const __global uchar* t, uint r, uint p, uint h) {
    return (uint8)(((const __global uint4*)(t + 80u + (p >> 1) * 128u + r * 32u))[h], (uint4)0u);
}
inline uint8 opened_q2k(uint8 v, uint p) {
    uint4 a = v.lo >> (4u * (p & 1u));
    return (uint8)(a, a >> 2) & 0x03030303u;
}
inline int sq_q2k(const __global uchar* t, uint r, uint s, uint h) { return t[16u + (s * 2u + h) * 4u + r]; }"#, ..DOT_FORMAT },
    DotFormat { kind: 10, name: "iq4xs", groups: "1u", scale: "char4", args: ", tab", src: r#"
inline uint8 raw_iq4xs(const __global uchar* t, uint r, uint p, uint h) {
    const __global uint2* a = (const __global uint2*)(t + 40u + p * 128u + r * 32u) + h * 2u;
    return (uint8)(a[0], a[1], (uint4)0u);
}
inline uint8 opened_iq4xs(uint8 v, uint p, const __local ushort* tab) {
    uchar16 b = as_uchar16(v.lo);
    uchar16 x = as_uchar16((ushort8)(tab[b.s0], tab[b.s1], tab[b.s2], tab[b.s3], tab[b.s4], tab[b.s5], tab[b.s6], tab[b.s7]));
    uchar16 y = as_uchar16((ushort8)(tab[b.s8], tab[b.s9], tab[b.sa], tab[b.sb], tab[b.sc], tab[b.sd], tab[b.se], tab[b.sf]));
    return (uint8)(as_uint4((uchar16)(x.even, y.even)), as_uint4((uchar16)(x.odd, y.odd)));
}
inline int sq_iq4xs(const __global uchar* t, uint r, uint s, uint h) { return ((const __global char*)t)[8u + s * 4u + r]; }"#, ..DOT_FORMAT },
    DotFormat { kind: 11, name: "iq2xxs", groups: "1u", d: "0.125f", args: ", $H, tab", src: r#"
inline uint8 raw_iq2xxs(const __global uchar* t, uint r, uint p, uint h) {
    const __global uint2* a = (const __global uint2*)(t + 40u + p * 64u + r * 16u);
    return (uint8)(a[0], a[1], 0u, 0u, 0u, 0u);
}
inline uint4 sub_iq2xxs(uint i, uint g, uint q, const __local ushort* tab) {
    uint a = tab[(i & 255u)], b = tab[((i >> 8) & 255u)];
    g = SIGNS_iq2xxs(g);
    return iq_signed(iq2_bytes((uint4)(a, a >> 8, b, b >> 8)), (uint4)(g, g >> 4, g >> 8, g >> 12));
}
inline uint8 opened_iq2xxs(uint8 v, uint p, uint h, const __local ushort* tab) {
    return (uint8)(sub_iq2xxs(v.s0 >> (16u * h), v.s2 >> (16u * h), v.s4 >> (4u * h), tab),
                   sub_iq2xxs(v.s1 >> (16u * h), v.s3 >> (16u * h), v.s4 >> (4u * h + 8u), tab));
}
inline int sq_iq2xxs(const __global uchar* t, uint r, uint s, uint h) { return t[8u + s * 4u + r]; }"#, ..DOT_FORMAT },
    DotFormat { kind: 12, name: "iq2xs", groups: "2u", halves: true, d: "0.125f", args: ", $H, tab", src: r#"
inline uint8 raw_iq2xs(const __global uchar* t, uint r, uint p, uint h) {
    const __global uint2* a = (const __global uint2*)(t + 40u + p * 64u + r * 16u);
    return (uint8)(a[0], a[1], 0u, 0u, 0u, 0u);
}
inline uint4 sub_iq2xs(uint i, uint g, uint q, const __local ushort* tab) {
    uint a = tab[(i & 255u) | ((g & 0x80u) << 1)], b = tab[((i >> 8) & 255u) | ((g & 0x8000u) >> 7)];
    g = SIGNS_iq2xs(g);
    return iq_signed(iq2_bytes((uint4)(a, a >> 8, b, b >> 8)), (uint4)(g, g >> 4, g >> 8, g >> 12));
}
inline uint8 opened_iq2xs(uint8 v, uint p, uint h, const __local ushort* tab) {
    return (uint8)(sub_iq2xs(v.s0 >> (16u * h), v.s2 >> (16u * h), v.s4 >> (4u * h), tab),
                   sub_iq2xs(v.s1 >> (16u * h), v.s3 >> (16u * h), v.s4 >> (4u * h + 8u), tab));
}
inline int sq_iq2xs(const __global uchar* t, uint r, uint s, uint h) { return (int)SCALE_iq2xs(t[8u + s * 4u + r], h); }"#, ..DOT_FORMAT },
    DotFormat { kind: 13, name: "iq2s", groups: "2u", halves: true, d: "0.125f", args: ", $H, tab", src: r#"
inline uint8 raw_iq2s(const __global uchar* t, uint r, uint p, uint h) {
    const __global uint2* a = (const __global uint2*)(t + 40u + p * 64u + r * 16u);
    return (uint8)(a[0], a[1], *(const __global ushort*)(t + 296u + p * 8u + r * 2u), 0u, 0u, 0u);
}
inline uint4 sub_iq2s(uint i, uint g, uint q, const __local ushort* tab) {
    uint a = tab[(i & 255u) | ((q & 3u) << 8)], b = tab[((i >> 8) & 255u) | ((q & 12u) << 6)];
    g = SIGNS_iq2s(g);
    return iq_signed(iq2_bytes((uint4)(a, a >> 8, b, b >> 8)), (uint4)(g, g >> 4, g >> 8, g >> 12));
}
inline uint8 opened_iq2s(uint8 v, uint p, uint h, const __local ushort* tab) {
    return (uint8)(sub_iq2s(v.s0 >> (16u * h), v.s2 >> (16u * h), v.s4 >> (4u * h), tab),
                   sub_iq2s(v.s1 >> (16u * h), v.s3 >> (16u * h), v.s4 >> (4u * h + 8u), tab));
}
inline int sq_iq2s(const __global uchar* t, uint r, uint s, uint h) { return (int)SCALE_iq2xs(t[8u + s * 4u + r], h); }"#, ..DOT_FORMAT },
    DotFormat { kind: 14, name: "iq3xxs", groups: "1u", d: "0.25f", args: ", $H, tab", src: r#"
inline uint8 raw_iq3xxs(const __global uchar* t, uint r, uint p, uint h) {
    const __global uint2* a = (const __global uint2*)(t + 40u + p * 64u + r * 16u);
    return (uint8)(a[0], a[1], *(const __global uint2*)(t + 296u + p * 32u + r * 8u), 0u, 0u);
}
inline uint4 sub_iq3xxs(uint i, uint g, uint q, const __local ushort* tab) {
    uint4 c = (uint4)(tab[(i & 255u)], tab[((i >> 8) & 255u)], tab[((i >> 16) & 255u)], tab[(i >> 24)]);
    return iq_signed(iq3xxs_bytes(c), (uint4)(g, g >> 4, g >> 8, g >> 12));
}
inline uint8 opened_iq3xxs(uint8 v, uint p, uint h, const __local ushort* tab) {
    return (uint8)(sub_iq3xxs(h ? v.s1 : v.s0, v.s4 >> (16u * h), v.s6 >> (4u * h), tab),
                   sub_iq3xxs(h ? v.s3 : v.s2, v.s5 >> (16u * h), v.s6 >> (4u * h + 8u), tab));
}
inline int sq_iq3xxs(const __global uchar* t, uint r, uint s, uint h) { return t[8u + s * 4u + r]; }"#, ..DOT_FORMAT },
    DotFormat { kind: 15, name: "iq3s", groups: "1u", args: ", $H, tab", src: r#"
inline uint8 raw_iq3s(const __global uchar* t, uint r, uint p, uint h) {
    const __global uint2* a = (const __global uint2*)(t + 40u + p * 64u + r * 16u);
    return (uint8)(a[0], a[1], *(const __global uint2*)(t + 296u + p * 32u + r * 8u), *(const __global ushort*)(t + 424u + p * 8u + r * 2u), 0u);
}
inline uint4 sub_iq3s(uint i, uint g, uint q, const __local ushort* tab) {
    uint4 c = (uint4)(tab[(i & 255u) | ((q >> 0u) & 1u) << 8], tab[((i >> 8) & 255u) | ((q >> 1u) & 1u) << 8], tab[((i >> 16) & 255u) | ((q >> 2u) & 1u) << 8], tab[(i >> 24) | ((q >> 3u) & 1u) << 8]);
    return iq_signed(iq3s_bytes(c), (uint4)(g, g >> 4, g >> 8, g >> 12));
}
inline uint8 opened_iq3s(uint8 v, uint p, uint h, const __local ushort* tab) {
    return (uint8)(sub_iq3s(h ? v.s1 : v.s0, v.s4 >> (16u * h), v.s6 >> (4u * h), tab),
                   sub_iq3s(h ? v.s3 : v.s2, v.s5 >> (16u * h), v.s6 >> (4u * h + 8u), tab));
}
inline int sq_iq3s(const __global uchar* t, uint r, uint s, uint h) { return t[8u + s * 4u + r]; }"#, ..DOT_FORMAT },
];

const DOT_HELPERS: &str = r#"
#define ONES 0x01010101u
// c + the sum of four products of signed bytes
inline int dp(uint a, uint b, int c) {
    int d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
inline int8 dp8(uint a, uint8 b, int8 c) {
    return (int8)(dp(a, b.s0, c.s0), dp(a, b.s1, c.s1), dp(a, b.s2, c.s2), dp(a, b.s3, c.s3),
                  dp(a, b.s4, c.s4), dp(a, b.s5, c.s5), dp(a, b.s6, c.s6), dp(a, b.s7, c.s7));
}
// one group: 256 values of one token
__kernel void quant8(const __global float* x, __global char* xq, __global float* xs, __global int* sums, uint bpr) {
    uint lid = get_local_id(0), at = get_global_id(1) * bpr + get_group_id(0);
    __local float lm[32];
    __local int li[32];
    float8 v = vload8(lid, x + at * 256u);
    float8 a = fabs(v);
    float4 m = fmax(a.lo, a.hi);
    lm[lid] = fmax(fmax(m.s0, m.s1), fmax(m.s2, m.s3));
    barrier(CLK_LOCAL_MEM_FENCE);
    float top = 0.0f;
    for (uint i = 0; i < 32u; ++i) top = fmax(top, lm[i]);
    int8 q = convert_int8_rte(v * (top > 0.0f ? 127.0f / top : 0.0f));
    vstore8(convert_char8_sat(q), lid, xq + at * 256u);
    int4 h = q.lo + q.hi;
    li[lid] = h.s0 + h.s1 + h.s2 + h.s3;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 8u) sums[at * 8u + lid] = li[lid * 4u] + li[lid * 4u + 1u] + li[lid * 4u + 2u] + li[lid * 4u + 3u];
    if (lid == 0u) xs[at] = top / 127.0f;
}
"#;

/// One token in whole numbers, as the CPU does it: inputs in 8 bits, four products in one instruction.
const DOT_SRC: &str = r#"
// Up to TOKS tokens. 8 threads share a row, each takes 32 of every 256 columns: it reads its weights once and goes through
// the tokens one after another, so every token gets the same bits as alone. The 16 rows of a group read the tokens
// together, BL blocks of 256 columns at a time.
#undef TOKS
#undef BL
#define TOKS $TOKS
#define BL (16 / TOKS)
__kernel __attribute__((reqd_work_group_size(128, 1, 1))) void dotv$TOKS_$X$NAME(
    const __global uchar* tiles,
    const __global uint4* xq,
    const __global float* xs,
    const __global int* sums,
    __global float* out,
    uint bpr,
    uint rows,
    uint stride,
    uint b_cnt,
    uint add_res,
    uint out_stride$MORE
) {
    uint lid = get_local_id(0), rg = get_group_id(0) * 4u + (lid >> 5);
    uint r = (lid >> 3) & 3u, s = lid & 7u, p = s >> 1, h = s & 1u, row = rg * 4u + r;$TASK_ONE
    __local float red[TOKS][128];
    __local uint4 lx[256];
    __local float lf[16];
#if $MIN == 1
    __local int ls[128];
#endif
#if $LUT
    // Local memory gives the values several times faster than the constant table; it is filled 16 bytes at a time.
    __local uint4 tab16[$LUT / 8];
    __local ushort* tab = (__local ushort*)tab16;
    for (uint i = lid; i < $LUT / 8; i += (uint)get_local_size(0)) tab16[i] = ((__constant uint4*)T_$NAME)[i];
    barrier(CLK_LOCAL_MEM_FENCE);
#endif
    float acc[TOKS];
    uint at[TOKS];
    #pragma unroll
    for (uint k = 0; k < TOKS; ++k) {
        acc[k] = 0.0f;
        at[k] = (TOKS > 1) ? min(k, b_cnt - 1u) * bpr : 0u;
    }
    const __global uchar* t = tiles + (ulong)(rg * bpr) * (ulong)stride;
    for (uint b0 = 0; b0 < bpr; b0 += BL) {
        uint n = min((uint)BL, bpr - b0);
        // Place in local memory: block, token, part.
        #pragma unroll
        for (uint i = lid; i < 256u; i += 128u) {
            uint b = i / (16u * TOKS);
            if (b < n) lx[i] = xq[(at[(i >> 4) % TOKS] + b0 + b) * 16u + (i & 15u)];
        }
        if (lid < 16u && lid / TOKS < n) lf[lid] = xs[at[lid % TOKS] + b0 + lid / TOKS];
#if $MIN == 1
        if (lid / (8u * TOKS) < n) ls[lid] = sums[(at[(lid >> 3) % TOKS] + b0 + lid / (8u * TOKS)) * 8u + (lid & 7u)];
#endif
        barrier(CLK_LOCAL_MEM_FENCE);
        if (row < rows) for (uint b = 0; b < n; ++b, t += stride) {
            uint8 raw = raw_$NAME(t, r, p, h);
            uint8 w = opened_$NAME(raw, p$ARGS_ONE);
            int sa = sq_$NAME(t, r, p * 2u, h), sc = sq_$NAME(t, r, p * 2u + 1u, h);
            float d = vload_half(r, (const __global half*)t);
#if $MIN
            float dm = vload_half(r, (const __global half*)(t + 8u));
#endif
#if $MIN == 1
            int mn = (int)t[48u + (lid & 31u)];
#endif
            #pragma unroll
            for (uint k = 0; k < TOKS; ++k) {
                if (TOKS > 2 && k >= b_cnt) break;
                uint in = (b * TOKS + k) * 16u + p * 4u + h;
                uint4 e = lx[in], o = lx[in + 2u];
                int a = dp(w.s0, e.s0, dp(w.s1, e.s1, dp(w.s2, e.s2, dp(w.s3, e.s3, 0))));
                int c = dp(w.s4, o.s0, dp(w.s5, o.s1, dp(w.s6, o.s2, dp(w.s7, o.s3, 0))));
#if $MIN == 2
                // Scale and minimum of 16 values in one byte.
                int ea = dp(ONES, e.s0, dp(ONES, e.s1, dp(ONES, e.s2, dp(ONES, e.s3, 0))));
                int oa = dp(ONES, o.s0, dp(ONES, o.s1, dp(ONES, o.s2, dp(ONES, o.s3, 0))));
                float f = d * (float)((sa & 15) * a + (sc & 15) * c);
                f -= dm * (float)((sa >> 4) * ea + (sc >> 4) * oa);
#else
                float f = d * $D * (float)(sa * a + sc * c);
#endif
#if $MIN == 1
                f -= dm * (float)(mn * ls[(b * TOKS + k) * 8u + s]);
#endif
                acc[k] = fma(f, lf[b * TOKS + k], acc[k]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #pragma unroll
    for (uint k = 0; k < TOKS; ++k) red[k][lid] = acc[k];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s == 0u && row < rows) {
        #pragma unroll
        for (uint k = 0; k < TOKS; ++k) {
            if (TOKS > 1 && k >= b_cnt) break;
            float v = 0.0f;
            for (uint i = 0; i < 8u; ++i) v += red[k][lid + i];
            __global float* to = out + k * out_stride + row;
            *to = (add_res != 0u) ? *to + v : v;
        }
    }
}
"#;

/// 64 rows by `TOKS` tokens. 64 columns at a time are opened into local memory; the next 64 are asked for before the
/// present ones are multiplied, so the card does not wait for its memory. Scales, minimums and sums of the inputs come
/// once for 256 columns.
const DOT_MANY_SRC: &str = r#"
#undef TOKS
#undef TH
#undef RW
#undef ST
#undef RS
#undef ASK
#define TOKS $TOKS
#define TH (2 * TOKS)
#define RW (128 / TH)
#define ST ($HALVES ? 1u : $G)
#define RS ((64 * ST + TH - 1) / TH)
#define ASK(at, pair) \
    _Pragma("unroll") for (uint n = 0; n < RW; ++n) nw[n] = raw_$NAME(wt[n] + (at) * stride, wr[n] & 3u, pair, wh[n]); \
    _Pragma("unroll") for (uint n = 0; n < 2u; ++n) nx[n] = xp[n][(at) * 16u + (pair) * 4u];
__kernel __attribute__((reqd_work_group_size(TH, 1, 1))) void dot$TOKS_$X$NAME(
    const __global uchar* tiles,
    const __global uint4* xq,
    const __global float* xs,
    const __global int* sums,
    __global float* out,
    uint bpr,
    uint rows,
    uint stride,
    uint b_cnt,
    uint add_res,
    uint out_stride$MORE
) {
    uint lid = get_local_id(0), row0 = get_group_id(0) * 64u, tok0 = get_group_id(1) * TOKS;$TASK
    uint rt = lid & 15u, ct = lid >> 4;
    uint last_tile = (rows - 1u) >> 2, last_tok = b_cnt - 1u;
    uint tu = TOK_AT(min(tok0 + (lid >> 1), last_tok)), tf = TOK_AT(min(tok0 + lid, last_tok));
    __local uint4 la[16 * 16];
    __local uint8 lb[16 * (TOKS / 8)];
    __local $SC lsc[8 * ST * 16];
    __local uchar4 lmn[8 * 16];
    __local short8 lsum[8 * (TOKS / 8)];
    __local float4 ld[16];
    __local float4 lm[16];
    __local float8 lx[TOKS / 8];
#if $LUT
    // Local memory gives the values several times faster than the constant table; it is filled 16 bytes at a time.
    __local uint4 tab16[$LUT / 8];
    __local ushort* tab = (__local ushort*)tab16;
    for (uint i = lid; i < $LUT / 8; i += (uint)get_local_size(0)) tab16[i] = ((__constant uint4*)T_$NAME)[i];
    barrier(CLK_LOCAL_MEM_FENCE);
#endif
    float8 c0 = (float8)0.0f, c1 = (float8)0.0f, c2 = (float8)0.0f, c3 = (float8)0.0f;

    // What this thread brings: 16 values of two sub-blocks of a row, 16 of a token.
    uint wr[RW], wh[RW], xn[2], xh[2];
    const __global uchar* wt[RW];
    const __global uint4* xp[2];
    #pragma unroll
    for (uint n = 0; n < RW; ++n) {
        uint id = lid + n * TH;
        wr[n] = id >> 1;
        wh[n] = id & 1u;
        wt[n] = tiles + (ulong)(min((row0 + wr[n]) >> 2, last_tile) * bpr) * (ulong)stride;
    }
    #pragma unroll
    for (uint n = 0; n < 2u; ++n) {
        uint id = lid + n * TH;
        xn[n] = id >> 2;
        xh[n] = id & 3u;
        xp[n] = xq + TOK_AT(min(tok0 + xn[n], last_tok)) * bpr * 16u + xh[n];
    }
    uint8 nw[RW];
    uint4 nx[2];
    ASK(0u, 0u)

    for (uint b = 0; b < bpr; ++b) {
        uint2 s[RS], dd = (uint2)0u, dm = (uint2)0u;
        float f = 0.0f;
        #pragma unroll
        for (uint n = 0; n < RS; ++n) {
            uint id = min(lid + n * TH, 64u * ST - 1u);
            s[n] = ((const __global uint2*)(tiles + (ulong)(min((row0 >> 2) + id / (4u * ST), last_tile) * bpr + b) * (ulong)stride + ($MIN ? 16u : 8u)))[id % (4u * ST)];
        }
#if $MIN == 1
        uint2 mn[RS];
        int4 u = *(const __global int4*)(sums + (tu * bpr + b) * 8u + (lid & 1u) * 4u);
        #pragma unroll
        for (uint n = 0; n < RS; ++n) {
            uint id = min(lid + n * TH, 63u);
            mn[n] = ((const __global uint2*)(tiles + (ulong)(min((row0 + id) >> 2, last_tile) * bpr + b) * (ulong)stride + 48u))[id & 3u];
        }
#endif
        if (lid < 16u) {
            const __global uint2* t = (const __global uint2*)(tiles + (ulong)(min((row0 >> 2) + lid, last_tile) * bpr + b) * (ulong)stride);
            dd = t[0];
#if $MIN
            dm = t[1];
#endif
        }
        if (lid < TOKS) f = xs[tf * bpr + b];
        #pragma unroll
        for (uint n = 0; n < RS; ++n) {
            uint id = lid + n * TH;
            if (id < 64u * ST) {
                __local uint* o = (__local uint*)lsc + (id % (4u * ST)) * 32u + id / (4u * ST);
                o[0] = s[n].s0;
                o[16] = s[n].s1;
            }
        }
#if $MIN == 1
        #pragma unroll
        for (uint n = 0; n < RS; ++n) {
            uint id = lid + n * TH;
            if (id < 64u) {
                uchar8 v = as_uchar8(mn[n]);
                __local uchar* o = (__local uchar*)lmn + id;
                o[0] = v.s0;
                o[64] = v.s1;
                o[128] = v.s2;
                o[192] = v.s3;
                o[256] = v.s4;
                o[320] = v.s5;
                o[384] = v.s6;
                o[448] = v.s7;
            }
        }
        {
            __local short* o = (__local short*)lsum + (lid & 1u) * 4u * TOKS + (lid >> 1);
            o[0] = (short)u.s0;
            o[TOKS] = (short)u.s1;
            o[2 * TOKS] = (short)u.s2;
            o[3 * TOKS] = (short)u.s3;
        }
#endif
#if $MIN
        if (lid < 16u) lm[lid] = vload_half4(0, (const half*)&dm);
#endif
        if (lid < 16u) ld[lid] = vload_half4(0, (const half*)&dd) * $D;
        if (lid < TOKS) ((__local float*)lx)[lid] = f;

        int8 p0 = (int8)0, p1 = (int8)0, p2 = (int8)0, p3 = (int8)0;
#if $MIN
        int8 m0 = (int8)0, m1 = (int8)0, m2 = (int8)0, m3 = (int8)0;
#endif
        #pragma unroll 1
        for (uint pr = 0; pr < 4u; ++pr) {
            #pragma unroll
            for (uint n = 0; n < RW; ++n) {
                uint8 v = opened_$NAME(nw[n], pr$ARGS_MANY);
                __local uint* o = (__local uint*)la + wh[n] * 256u + wr[n];
                o[0] = v.s0;
                o[64] = v.s1;
                o[128] = v.s2;
                o[192] = v.s3;
                o[512] = v.s4;
                o[576] = v.s5;
                o[640] = v.s6;
                o[704] = v.s7;
            }
            #pragma unroll
            for (uint n = 0; n < 2u; ++n) {
                __local uint* o = (__local uint*)lb + xh[n] * 4u * TOKS + xn[n];
                o[0] = nx[n].s0;
                o[TOKS] = nx[n].s1;
                o[2 * TOKS] = nx[n].s2;
                o[3 * TOKS] = nx[n].s3;
            }
            uint next = (pr + 1u) & 3u, at = min(b + (pr == 3u ? 1u : 0u), bpr - 1u);
            ASK(at, next)
            barrier(CLK_LOCAL_MEM_FENCE);
            #pragma unroll
            for (uint g = 0; g < 2u * $G; ++g) {
                int8 q0 = (int8)0, q1 = (int8)0, q2 = (int8)0, q3 = (int8)0;
                #pragma unroll
                for (uint k = g * (8u / $G); k < (g + 1u) * (8u / $G); ++k) {
                    uint4 a = la[k * 16u + rt];
                    uint8 v = lb[k * (TOKS / 8u) + ct];
                    q0 = dp8(a.s0, v, q0);
                    q1 = dp8(a.s1, v, q1);
                    q2 = dp8(a.s2, v, q2);
                    q3 = dp8(a.s3, v, q3);
                }
#if $HALVES
                int4 sc = ((convert_int4(lsc[(pr * 2u + (g >> 1)) * 16u + rt]) >> (int4)(4 * (int)(g & 1u))) & 15) * 2 + 1;
#else
                int4 sc = convert_int4(lsc[(pr * 2u * $G + g) * 16u + rt]);
#endif
#if $MIN == 2
                int8 sum = (int8)0;
                #pragma unroll
                for (uint k = g * (8u / $G); k < (g + 1u) * (8u / $G); ++k) sum = dp8(ONES, lb[k * (TOKS / 8u) + ct], sum);
                int4 mc = sc >> 4;
                sc &= 15;
                m0 += mc.s0 * sum;
                m1 += mc.s1 * sum;
                m2 += mc.s2 * sum;
                m3 += mc.s3 * sum;
#endif
                p0 += sc.s0 * q0;
                p1 += sc.s1 * q1;
                p2 += sc.s2 * q2;
                p3 += sc.s3 * q3;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float4 d = ld[rt];
        float8 fx = lx[ct];
        c0 += fx * (d.s0 * convert_float8(p0));
        c1 += fx * (d.s1 * convert_float8(p1));
        c2 += fx * (d.s2 * convert_float8(p2));
        c3 += fx * (d.s3 * convert_float8(p3));
#if $MIN == 1
        #pragma unroll
        for (uint g = 0; g < 8u; ++g) {
            int4 a = convert_int4(lmn[g * 16u + rt]);
            int8 v = convert_int8(lsum[g * (TOKS / 8u) + ct]);
            m0 += a.s0 * v;
            m1 += a.s1 * v;
            m2 += a.s2 * v;
            m3 += a.s3 * v;
        }
#endif
#if $MIN
        float4 e = lm[rt];
        c0 -= fx * (e.s0 * convert_float8(m0));
        c1 -= fx * (e.s1 * convert_float8(m1));
        c2 -= fx * (e.s2 * convert_float8(m2));
        c3 -= fx * (e.s3 * convert_float8(m3));
#endif
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float c[4][8];
    vstore8(c0, 0, c[0]);
    vstore8(c1, 0, c[1]);
    vstore8(c2, 0, c[2]);
    vstore8(c3, 0, c[3]);
    for (uint j = 0; j < 8u; ++j) for (uint i = 0; i < 4u; ++i) {
        uint row = row0 + rt * 4u + i, tok = tok0 + ct * 8u + j;
        if (row < rows && tok < b_cnt) {
            __global float* p = out + tok * out_stride + row;
            *p = (add_res != 0u) ? *p + c[i][j] : c[i][j];
        }
    }
}
"#;

const OPENCL_KERNEL_SRC: &str = r#"
__kernel void rmsnorm_batch(
    const __global float* x,
    const __global float* weight,
    __global float* out,
    uint dim,
    float eps,
    uint x_off,
    uint o_off,
    uint in_stride,
    uint out_stride,
    uint add,
    float gain
) {
    uint lid = get_local_id(0);
    uint lsz = get_local_size(0);
    uint bi  = get_global_id(1);
    const __global float* xs = x + x_off + bi * in_stride;
    __global float* os = out + o_off + bi * out_stride;

    __local float smem[256];
    float ss = 0.0f;
    for (uint i = lid; i < dim; i += lsz) {
        float v = xs[i];
        ss = fma(v, v, ss);
    }
    smem[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) smem[lid] += smem[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = rsqrt(smem[0] / (float)dim + eps);
    for (uint i = lid; i < dim; i += lsz) {
        float v = xs[i] * inv * weight[i];
        os[i] = (add != 0u) ? (os[i] + v) * gain : v;
    }
    for (uint i = dim + lid; i < out_stride; i += lsz) {
        os[i] = 0.0f;
    }
}

// 128-byte coalesced LDG.U32 + float4 + hardware vload_half + __local LUT + 1-barrier Tile4x256Q4!
// 4 warps/WG (128 threads = 16 rows/WG), 8 lanes/row (lane = r*8 + c4 -> 4 cols/lane).
__kernel void gemv_tile4_q4(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint add_res
) {
    uint lid  = get_local_id(0);
    uint warp = lid >> 5;
    uint lane = lid & 31u;
    uint r    = lane >> 3;
    uint c4   = lane & 7u;
    uint rg   = get_group_id(0) * 4u + warp;
    uint row  = rg * 4u + r;

    __local float2 lut_q4[256];
    __local float red[4][4][8];
    lut_q4[lid]        = (float2)((float)(lid & 0x0Fu), (float)(lid >> 4));
    lut_q4[lid + 128u] = (float2)((float)((lid + 128u) & 0x0Fu), (float)((lid + 128u) >> 4));
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc = 0.0f;
    if (row < rows) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            float d = vload_half(r, (const __global half*)t);
            float m = vload_half(r, (const __global half*)(t + 8u));
            const __global uint* mnp = (const __global uint*)(t + 48u + r * 8u);
            uint mn0 = mnp[0];
            uint mn1 = mnp[1];
            const __global float* xb = x + b * 256u;

            for (uint pair = 0; pair < 4u; ++pair) {
                uint s0 = pair * 2u;
                uint s1 = s0 + 1u;
                float ds0 = d * (float)t[16u + s0 * 4u + r];
                float ds1 = d * (float)t[16u + s1 * 4u + r];
                uint mw = (pair < 2u) ? mn0 : mn1;
                uint ms = (pair & 1u) * 16u;
                float dm0 = m * (float)((mw >> ms) & 0xFFu);
                float dm1 = m * (float)((mw >> (ms + 8u)) & 0xFFu);

                uint q4 = ((const __global uint*)(t + 80u + pair * 128u))[lane];
                float2 q0 = lut_q4[q4 & 0xFFu];
                float2 q1 = lut_q4[(q4 >> 8) & 0xFFu];
                float2 q2 = lut_q4[(q4 >> 16) & 0xFFu];
                float2 q3 = lut_q4[q4 >> 24];

                float4 x0 = ((const __global float4*)(xb + s0 * 32u))[c4];
                float4 x1 = ((const __global float4*)(xb + s1 * 32u))[c4];

                float p0 = fma(q0.x, x0.x, fma(q1.x, x0.y, fma(q2.x, x0.z, q3.x * x0.w)));
                float p1 = fma(q0.y, x1.x, fma(q1.y, x1.y, fma(q2.y, x1.z, q3.y * x1.w)));
                float sx0 = (x0.x + x0.y) + (x0.z + x0.w);
                float sx1 = (x1.x + x1.y) + (x1.z + x1.w);
                acc = fma(ds0, p0, fma(-dm0, sx0, fma(ds1, p1, fma(-dm1, sx1, acc))));
            }
        }
    }
    red[warp][r][c4] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 == 0u && row < rows) {
        float val = ((red[warp][r][0] + red[warp][r][1]) + (red[warp][r][2] + red[warp][r][3]))
                  + ((red[warp][r][4] + red[warp][r][5]) + (red[warp][r][6] + red[warp][r][7]));
        if (add_res != 0u) out[row] += val;
        else out[row] = val;
    }
}

// Native Tile4x256Q4_0 (576 B = 4.50 bpw): exact GGUF FP16 scales + (q - 8) LUT.
__kernel void gemv_tile4_q4_0(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint add_res
) {
    uint lid  = get_local_id(0);
    uint warp = lid >> 5;
    uint lane = lid & 31u;
    uint r    = lane >> 3;
    uint c4   = lane & 7u;
    uint rg   = get_group_id(0) * 4u + warp;
    uint row  = rg * 4u + r;

    __local float2 lut_q4_0[256];
    __local float red[4][4][8];
    lut_q4_0[lid]        = (float2)((float)(lid & 0x0Fu) - 8.0f, (float)(lid >> 4) - 8.0f);
    lut_q4_0[lid + 128u] = (float2)((float)((lid + 128u) & 0x0Fu) - 8.0f, (float)((lid + 128u) >> 4) - 8.0f);
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc = 0.0f;
    if (row < rows) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            const __global float* xb = x + b * 256u;

            for (uint pair = 0; pair < 4u; ++pair) {
                uint s0 = pair * 2u;
                uint s1 = s0 + 1u;
                float ds0 = vload_half(r, (const __global half*)(t + s0 * 8u));
                float ds1 = vload_half(r, (const __global half*)(t + s1 * 8u));

                uint q4 = ((const __global uint*)(t + 64u + pair * 128u))[lane];
                float2 q0 = lut_q4_0[q4 & 0xFFu];
                float2 q1 = lut_q4_0[(q4 >> 8) & 0xFFu];
                float2 q2 = lut_q4_0[(q4 >> 16) & 0xFFu];
                float2 q3 = lut_q4_0[q4 >> 24];

                float4 x0 = ((const __global float4*)(xb + s0 * 32u))[c4];
                float4 x1 = ((const __global float4*)(xb + s1 * 32u))[c4];

                float p0 = fma(q0.x, x0.x, fma(q1.x, x0.y, fma(q2.x, x0.z, q3.x * x0.w)));
                float p1 = fma(q0.y, x1.x, fma(q1.y, x1.y, fma(q2.y, x1.z, q3.y * x1.w)));
                acc = fma(ds0, p0, fma(ds1, p1, acc));
            }
        }
    }
    red[warp][r][c4] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 == 0u && row < rows) {
        float val = ((red[warp][r][0] + red[warp][r][1]) + (red[warp][r][2] + red[warp][r][3]))
                  + ((red[warp][r][4] + red[warp][r][5]) + (red[warp][r][6] + red[warp][r][7]));
        if (add_res != 0u) out[row] += val;
        else out[row] = val;
    }
}

__kernel void gemv_tile4_q4_1(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint add_res
) {
    uint lid  = get_local_id(0);
    uint warp = lid >> 5;
    uint lane = lid & 31u;
    uint r    = lane >> 3;
    uint c4   = lane & 7u;
    uint rg   = get_group_id(0) * 4u + warp;
    uint row  = rg * 4u + r;

    __local float2 lut_q4[256];
    __local float red[4][4][8];
    lut_q4[lid]        = (float2)((float)(lid & 0x0Fu), (float)(lid >> 4));
    lut_q4[lid + 128u] = (float2)((float)((lid + 128u) & 0x0Fu), (float)((lid + 128u) >> 4));
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc = 0.0f;
    if (row < rows) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            const __global float* xb = x + b * 256u;

            for (uint pair = 0; pair < 4u; ++pair) {
                uint s0 = pair * 2u;
                uint s1 = s0 + 1u;
                float ds0 = vload_half(r, (const __global half*)(t + s0 * 8u));
                float ds1 = vload_half(r, (const __global half*)(t + s1 * 8u));
                float ms0 = vload_half(r, (const __global half*)(t + 64u + s0 * 8u));
                float ms1 = vload_half(r, (const __global half*)(t + 64u + s1 * 8u));

                uint q4 = ((const __global uint*)(t + 128u + pair * 128u))[lane];
                float2 q0 = lut_q4[q4 & 0xFFu];
                float2 q1 = lut_q4[(q4 >> 8) & 0xFFu];
                float2 q2 = lut_q4[(q4 >> 16) & 0xFFu];
                float2 q3 = lut_q4[q4 >> 24];

                float4 x0 = ((const __global float4*)(xb + s0 * 32u))[c4];
                float4 x1 = ((const __global float4*)(xb + s1 * 32u))[c4];

                float p0 = fma(q0.x, x0.x, fma(q1.x, x0.y, fma(q2.x, x0.z, q3.x * x0.w)));
                float p1 = fma(q0.y, x1.x, fma(q1.y, x1.y, fma(q2.y, x1.z, q3.y * x1.w)));
                float sx0 = (x0.x + x0.y) + (x0.z + x0.w);
                float sx1 = (x1.x + x1.y) + (x1.z + x1.w);
                acc = fma(ds0, p0, fma(ms0, sx0, fma(ds1, p1, fma(ms1, sx1, acc))));
            }
        }
    }
    red[warp][r][c4] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 == 0u && row < rows) {
        float val = ((red[warp][r][0] + red[warp][r][1]) + (red[warp][r][2] + red[warp][r][3]))
                  + ((red[warp][r][4] + red[warp][r][5]) + (red[warp][r][6] + red[warp][r][7]));
        if (add_res != 0u) out[row] += val;
        else out[row] = val;
    }
}

// Native Tile4x256Q5_0 (704 B) and Tile4x256Q5K (720 B) kernels.
__kernel void gemv_tile4_q5_0(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint add_res
) {
    uint lid  = get_local_id(0);
    uint warp = lid >> 5;
    uint lane = lid & 31u;
    uint r    = lane >> 3;
    uint c4   = lane & 7u;
    uint rg   = get_group_id(0) * 4u + warp;
    uint row  = rg * 4u + r;

    __local float red[4][4][8];
    float acc = 0.0f;
    if (row < rows) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            const __global float* xb = x + b * 256u;
            uint qh4 = ((const __global uint*)(t + 576u))[lane];

            for (uint pair = 0; pair < 4u; ++pair) {
                uint s0 = pair * 2u;
                uint s1 = s0 + 1u;
                float ds0 = vload_half(r, (const __global half*)(t + s0 * 8u));
                float ds1 = vload_half(r, (const __global half*)(t + s1 * 8u));
                uint q4 = ((const __global uint*)(t + 64u + pair * 128u))[lane];

                float4 w0 = (float4)(
                    (float)((int)(((q4       ) & 0x0Fu) | (((qh4        >> s0) & 1u) << 4)) - 16),
                    (float)((int)(((q4 >>  8u) & 0x0Fu) | ((((qh4 >>  8u) >> s0) & 1u) << 4)) - 16),
                    (float)((int)(((q4 >> 16u) & 0x0Fu) | ((((qh4 >> 16u) >> s0) & 1u) << 4)) - 16),
                    (float)((int)(((q4 >> 24u) & 0x0Fu) | ((((qh4 >> 24u) >> s0) & 1u) << 4)) - 16)
                );
                float4 w1 = (float4)(
                    (float)((int)(((q4 >>  4u) & 0x0Fu) | (((qh4        >> s1) & 1u) << 4)) - 16),
                    (float)((int)(((q4 >> 12u) & 0x0Fu) | ((((qh4 >>  8u) >> s1) & 1u) << 4)) - 16),
                    (float)((int)(((q4 >> 20u) & 0x0Fu) | ((((qh4 >> 16u) >> s1) & 1u) << 4)) - 16),
                    (float)((int)(((q4 >> 28u) & 0x0Fu) | ((((qh4 >> 24u) >> s1) & 1u) << 4)) - 16)
                );
                float4 x0 = ((const __global float4*)(xb + s0 * 32u))[c4];
                float4 x1 = ((const __global float4*)(xb + s1 * 32u))[c4];
                acc = fma(ds0, dot(w0, x0), fma(ds1, dot(w1, x1), acc));
            }
        }
    }
    red[warp][r][c4] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 == 0u && row < rows) {
        float val = ((red[warp][r][0] + red[warp][r][1]) + (red[warp][r][2] + red[warp][r][3]))
                  + ((red[warp][r][4] + red[warp][r][5]) + (red[warp][r][6] + red[warp][r][7]));
        if (add_res != 0u) out[row] += val;
        else out[row] = val;
    }
}

__kernel void gemv_tile4_q5k(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint add_res
) {
    uint lid  = get_local_id(0);
    uint warp = lid >> 5;
    uint lane = lid & 31u;
    uint r    = lane >> 3;
    uint c4   = lane & 7u;
    uint rg   = get_group_id(0) * 4u + warp;
    uint row  = rg * 4u + r;

    __local float red[4][4][8];
    float acc = 0.0f;
    if (row < rows) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            float d = vload_half(r, (const __global half*)t);
            float m = vload_half(r, (const __global half*)(t + 8u));
            const __global uint* mnp = (const __global uint*)(t + 48u + r * 8u);
            uint mn0 = mnp[0];
            uint mn1 = mnp[1];
            uint qh4 = ((const __global uint*)(t + 592u))[lane];
            const __global float* xb = x + b * 256u;

            for (uint pair = 0; pair < 4u; ++pair) {
                uint s0 = pair * 2u;
                uint s1 = s0 + 1u;
                float ds0 = d * (float)t[16u + s0 * 4u + r];
                float ds1 = d * (float)t[16u + s1 * 4u + r];
                uint mw = (pair < 2u) ? mn0 : mn1;
                uint ms = (pair & 1u) * 16u;
                float dm0 = m * (float)((mw >> ms) & 0xFFu);
                float dm1 = m * (float)((mw >> (ms + 8u)) & 0xFFu);

                uint q4 = ((const __global uint*)(t + 80u + pair * 128u))[lane];
                float4 q0 = (float4)(
                    (float)(((q4       ) & 0x0Fu) | (((qh4        >> s0) & 1u) << 4)),
                    (float)(((q4 >>  8u) & 0x0Fu) | ((((qh4 >>  8u) >> s0) & 1u) << 4)),
                    (float)(((q4 >> 16u) & 0x0Fu) | ((((qh4 >> 16u) >> s0) & 1u) << 4)),
                    (float)(((q4 >> 24u) & 0x0Fu) | ((((qh4 >> 24u) >> s0) & 1u) << 4))
                );
                float4 q1 = (float4)(
                    (float)(((q4 >>  4u) & 0x0Fu) | (((qh4        >> s1) & 1u) << 4)),
                    (float)(((q4 >> 12u) & 0x0Fu) | ((((qh4 >>  8u) >> s1) & 1u) << 4)),
                    (float)(((q4 >> 20u) & 0x0Fu) | ((((qh4 >> 16u) >> s1) & 1u) << 4)),
                    (float)(((q4 >> 28u) & 0x0Fu) | ((((qh4 >> 24u) >> s1) & 1u) << 4))
                );
                float4 x0 = ((const __global float4*)(xb + s0 * 32u))[c4];
                float4 x1 = ((const __global float4*)(xb + s1 * 32u))[c4];
                float sx0 = (x0.x + x0.y) + (x0.z + x0.w);
                float sx1 = (x1.x + x1.y) + (x1.z + x1.w);
                acc = fma(ds0, dot(q0, x0), fma(-dm0, sx0, fma(ds1, dot(q1, x1), fma(-dm1, sx1, acc))));
            }
        }
    }
    red[warp][r][c4] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 == 0u && row < rows) {
        float val = ((red[warp][r][0] + red[warp][r][1]) + (red[warp][r][2] + red[warp][r][3]))
                  + ((red[warp][r][4] + red[warp][r][5]) + (red[warp][r][6] + red[warp][r][7]));
        if (add_res != 0u) out[row] += val;
        else out[row] = val;
    }
}

// Native Microsoft BitNet b1.58 I2_S (2.0 bpw) — GPU T-MAC 4KB LUT + 128B LDG.U32 + 1-barrier!
__kernel void gemv_tile4_i2s(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    float scale,
    uint add_res
) {
    uint lid  = get_local_id(0);
    uint warp = lid >> 5;
    uint lane = lid & 31u;
    uint r    = lane >> 3;
    uint c4   = lane & 7u;
    uint rg   = get_group_id(0) * 4u + warp;
    uint row  = rg * 4u + r;

    __local float4 lut_i2s[256];
    __local float red[4][4][8];
    uint i0 = lid, i1 = lid + 128u;
    lut_i2s[i0] = (float4)((float)((i0 >> 6) & 3u) - 1.0f, (float)((i0 >> 4) & 3u) - 1.0f, (float)((i0 >> 2) & 3u) - 1.0f, (float)(i0 & 3u) - 1.0f);
    lut_i2s[i1] = (float4)((float)((i1 >> 6) & 3u) - 1.0f, (float)((i1 >> 4) & 3u) - 1.0f, (float)((i1 >> 2) & 3u) - 1.0f, (float)(i1 & 3u) - 1.0f);
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc = 0.0f;
    if (row < rows) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * 256ul;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * 256ul;
            for (uint half_i = 0; half_i < 2u; ++half_i) {
                const __global float* xh = x + b * 256u + half_i * 128u;
                float4 x0 = ((const __global float4*)(xh +  0u))[c4];
                float4 x1 = ((const __global float4*)(xh + 32u))[c4];
                float4 x2 = ((const __global float4*)(xh + 64u))[c4];
                float4 x3 = ((const __global float4*)(xh + 96u))[c4];

                uint p = ((const __global uint*)(t + half_i * 128u))[lane];
                float4 w0 = lut_i2s[p & 0xFFu];
                float4 w1 = lut_i2s[(p >> 8) & 0xFFu];
                float4 w2 = lut_i2s[(p >> 16) & 0xFFu];
                float4 w3 = lut_i2s[p >> 24];

                acc += dot(w0, (float4)(x0.x, x1.x, x2.x, x3.x))
                     + dot(w1, (float4)(x0.y, x1.y, x2.y, x3.y))
                     + dot(w2, (float4)(x0.z, x1.z, x2.z, x3.z))
                     + dot(w3, (float4)(x0.w, x1.w, x2.w, x3.w));
            }
        }
    }
    red[warp][r][c4] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 == 0u && row < rows) {
        float val = (((red[warp][r][0] + red[warp][r][1]) + (red[warp][r][2] + red[warp][r][3]))
                  +  ((red[warp][r][4] + red[warp][r][5]) + (red[warp][r][6] + red[warp][r][7]))) * scale;
        if (add_res != 0u) out[row] += val;
        else out[row] = val;
    }
}

// Native Tile4x256Q6 & Tile4x256Q8 — 128B coalesced LDG.U32 + 1-barrier reduction.
__kernel void gemv_tile4_q6(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint add_res
) {
    uint warp = get_local_id(0) >> 5;
    uint lane = get_local_id(0) & 31u;
    uint r    = lane >> 3;
    uint c4   = lane & 7u;
    uint hsub = c4 >> 2;
    uint rg   = get_group_id(0) * 4u + warp;
    uint row  = rg * 4u + r;

    __local float red[4][4][8];
    float acc = 0.0f;

    if (row < rows) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            float d = vload_half(r, (const __global half*)t);
            const __global char* sc = (const __global char*)(t + 8u);
            const __global float* xb = x + b * 256u;

            for (uint grp = 0; grp < 2u; ++grp) {
                uint qh4 = ((const __global uint*)(t + 584u + grp * 128u))[lane];
                for (uint p_in = 0; p_in < 2u; ++p_in) {
                    uint pair = grp * 2u + p_in;
                    uint ql4 = ((const __global uint*)(t + 72u + pair * 128u))[lane];
                    for (uint hl = 0; hl < 2u; ++hl) {
                        uint c = pair * 2u + hl;
                        uint sh_lo = hl * 4u;
                        uint sh_hi = (p_in * 2u + hl) * 2u;
                        float sd = d * (float)sc[(c * 2u + hsub) * 4u + r];
                        float4 qf = (float4)(
                            (float)((int)(((ql4        >> sh_lo) & 0x0Fu) | (((qh4        >> sh_hi) & 3u) << 4)) - 32),
                            (float)((int)((((ql4 >> 8) >> sh_lo) & 0x0Fu) | ((((qh4 >> 8) >> sh_hi) & 3u) << 4)) - 32),
                            (float)((int)((((ql4 >> 16)>> sh_lo) & 0x0Fu) | ((((qh4 >> 16)>> sh_hi) & 3u) << 4)) - 32),
                            (float)((int)((((ql4 >> 24)>> sh_lo) & 0x0Fu) | ((((qh4 >> 24)>> sh_hi) & 3u) << 4)) - 32)
                        );
                        float4 xv = ((const __global float4*)(xb + c * 32u))[c4];
                        acc = fma(sd, dot(qf, xv), acc);
                    }
                }
            }
        }
    }
    red[warp][r][c4] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 == 0u && row < rows) {
        float val = ((red[warp][r][0] + red[warp][r][1]) + (red[warp][r][2] + red[warp][r][3]))
                  + ((red[warp][r][4] + red[warp][r][5]) + (red[warp][r][6] + red[warp][r][7]));
        if (add_res != 0u) out[row] += val;
        else out[row] = val;
    }
}

__kernel void gemv_tile4_q8(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint add_res
) {
    uint warp = get_local_id(0) >> 5;
    uint lane = get_local_id(0) & 31u;
    uint r    = lane >> 3;
    uint c4   = lane & 7u;
    uint hsub = c4 >> 2;
    uint rg   = get_group_id(0) * 4u + warp;
    uint row  = rg * 4u + r;

    __local float red[4][4][8];
    float acc = 0.0f;

    if (row < rows) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            float d = vload_half(r, (const __global half*)t);
            const __global char* sc = (const __global char*)(t + 8u);
            const __global float* xb = x + b * 256u;

            for (uint c = 0; c < 8u; ++c) {
                uint q4 = ((const __global uint*)(t + 72u + c * 128u))[lane];
                float sd = d * (float)sc[(c * 2u + hsub) * 4u + r];
                float4 qf = (float4)((float)(char)(q4 & 0xFFu), (float)(char)((q4 >> 8) & 0xFFu), (float)(char)((q4 >> 16) & 0xFFu), (float)(char)(q4 >> 24));
                float4 xv = ((const __global float4*)(xb + c * 32u))[c4];
                acc = fma(sd, dot(qf, xv), acc);
            }
        }
    }
    red[warp][r][c4] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 == 0u && row < rows) {
        float val = ((red[warp][r][0] + red[warp][r][1]) + (red[warp][r][2] + red[warp][r][3]))
                  + ((red[warp][r][4] + red[warp][r][5]) + (red[warp][r][6] + red[warp][r][7]));
        if (add_res != 0u) out[row] += val;
        else out[row] = val;
    }
}

__kernel void act_mul_batch(
    __global float* gate_io,
    const __global float* up,
    uint m,
    uint m_pad,
    uint total_n,
    uint kind
) {
    uint i = get_global_id(0);
    if (i >= total_n) return;
    if ((i % m_pad) >= m) {
        gate_io[i] = 0.0f;
        return;
    }
    float g = gate_io[i];
    float a;
    if (kind == 2u) {
        gate_io[i] = g / (1.0f + exp(-up[i]));
        return;
    }
    if (kind == 3u) {
        a = g / (1.0f + exp(-1.5957692f * g * (1.0f + 0.044715f * g * g)));
    } else if (kind != 0u) {
        float r = fmax(g, 0.0f);
        a = r * r;
    } else {
        a = g / (1.0f + exp(-g));
    }
    gate_io[i] = a * up[i];
}

__kernel void embed_lookup_q8_0(
    const __global uchar* rows,
    const __global uint* tok_ids,
    __global float* out,
    uint d,
    uint row_bytes,
    uint b_cnt
) {
    uint idx = get_global_id(0);
    if (idx >= b_cnt * d) return;
    uint bi = idx / d;
    uint col = idx - bi * d;
    uint tok = tok_ids[bi];
    uint blk = col >> 5;
    uint j   = col & 31u;
    const __global uchar* bp = rows + (ulong)tok * (ulong)row_bytes + blk * 34u;
    float scale = vload_half(0, (const __global half*)bp);
    char q = (char)bp[2u + j];
    out[idx] = scale * (float)q;
}

__kernel void embed_lookup_q6(
    const __global uchar* tiles,
    const __global uint* tok_ids,
    __global float* out,
    uint d,
    uint bpr,
    uint b_cnt
) {
    uint idx = get_global_id(0);
    if (idx >= b_cnt * d) return;
    uint bi = idx / d;
    uint col = idx - bi * d;
    uint tok = tok_ids[bi], r = tok & 3u;
    uint e = col & 255u, s = e >> 5, l = e & 31u;
    const __global uchar* t = tiles + (ulong)((tok >> 2) * bpr + (col >> 8)) * 840ul;
    uint lo = (t[72u + (s >> 1) * 128u + r * 32u + l] >> (4u * (s & 1u))) & 15u;
    uint hi = (t[584u + (s >> 2) * 128u + r * 32u + l] >> (2u * (s & 3u))) & 3u;
    float sc = (float)(char)t[8u + (e >> 4) * 4u + r];
    out[idx] = vload_half(r, (const __global half*)t) * sc * (float)((int)(lo | (hi << 4)) - 32);
}

// Best of every group's share of the vocabulary; the processor picks the best of the groups.
__kernel void argmax(const __global float* v, __global uint* ids, __global float* vals, uint n) {
    uint lid = get_local_id(0), step = (uint)get_global_size(0), tok = get_global_id(1), at = tok * get_num_groups(0) + get_group_id(0);
    v += tok * n;
    __local float lv[32];
    __local uint li[32];
    float best = -3.4e38f;
    uint id = 0u;
    for (uint i = (uint)get_global_id(0); i < n; i += step) {
        float x = v[i];
        if (x > best) { best = x; id = i; }
    }
    lv[lid] = best;
    li[lid] = id;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0u) {
        for (uint i = 1u; i < 32u; ++i) if (lv[i] > best) { best = lv[i]; id = li[i]; }
        vals[at] = best;
        ids[at] = id;
    }
}

// Scores of the vocabulary, Q8_0 rows: 16 rows in a group, 8 threads for a row.
__kernel void logits_q8_0(
    const __global uchar* rows,
    const __global float* x,
    __global float* logits,
    uint vocab_size,
    uint d,
    uint row_bytes,
    __local float* x_smem,
    uint x_at,
    uint out_at
) {
    x += x_at;
    logits += out_at;
    uint lid = get_local_id(0);
    uint sub = lid >> 3;
    uint l8  = lid & 7u;
    uint gid = get_group_id(0);
    uint n_groups = get_num_groups(0);
    uint n_blocks = d >> 5;

    __local float lut_i8[256];
    __local float red[16][8];

    lut_i8[lid]        = (float)(char)lid;
    lut_i8[lid + 128u] = (float)(char)(lid + 128u);
    if (d <= 4096u) {
        for (uint i = lid; i < d; i += 128u) x_smem[i] = x[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint stride_rows = n_groups * 16u;
    uint start_row = gid * 16u + sub;
    uint n_iters = (vocab_size + stride_rows - 1u) / stride_rows;
    for (uint it = 0u; it < n_iters; ++it) {
        uint v = it * stride_rows + start_row;
        float acc = 0.0f;
        if (v < vocab_size) {
            const __global uchar* rp = rows + (ulong)v * (ulong)row_bytes;
            for (uint blk = 0; blk < n_blocks; ++blk) {
                const __global uchar* bp = rp + blk * 34u;
                float scale = vload_half(0, (const __global half*)bp);
                const __global ushort* qp16 = (const __global ushort*)(bp + 2u + l8 * 4u);
                ushort w01 = qp16[0];
                ushort w23 = qp16[1];
                float4 qf = (float4)(lut_i8[w01 & 0xFFu], lut_i8[w01 >> 8], lut_i8[w23 & 0xFFu], lut_i8[w23 >> 8]);
                uint xb = blk * 32u + l8 * 4u;
                float4 xv = (d <= 4096u)
                    ? (float4)(x_smem[xb], x_smem[xb + 1u], x_smem[xb + 2u], x_smem[xb + 3u])
                    : ((const __global float4*)(x + blk * 32u))[l8];
                acc = fma(scale, dot(qf, xv), acc);
            }
        }
        red[sub][l8] = acc;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (l8 == 0u && v < vocab_size) {
            float dot_v = ((red[sub][0] + red[sub][1]) + (red[sub][2] + red[sub][3]))
                        + ((red[sub][4] + red[sub][5]) + (red[sub][6] + red[sub][7]));
            logits[v] = dot_v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::f32_to_f16;
    use crate::simd::quantize_kv_q8;

    struct Rng(u32);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0
        }
        fn float(&mut self) -> f32 {
            (self.next() % 20001) as f32 / 10000.0 - 1.0
        }
        /// A half between 2^-10 and 2^-8.
        fn half(&mut self) -> [u8; 2] {
            (0x1400u16 + (self.next() % 0x800) as u16).to_le_bytes()
        }
    }

    unsafe fn read(api: &OpenClApi, q: ClCommandQueue, buf: &GpuBuf, n: usize) -> Vec<f32> {
        let mut v = vec![0f32; n];
        let e = (api.clEnqueueReadBuffer)(q, buf.mem, CL_TRUE, 0, n * 4, v.as_mut_ptr() as *mut c_void, 0, ptr::null(), ptr::null_mut());
        assert_eq!(e, CL_SUCCESS);
        v
    }

    fn assert_near(a: &[f32], b: &[f32], within: f32, what: &str) {
        let top = a.iter().fold(0f32, |m, v| m.max(v.abs()));
        let off = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(top > 0.0 && off <= top * within, "{what}: off by {off}, largest value {top}");
    }

    /// Kind, bytes of a tile, bytes of scales at its start.
    const FORMATS: [(GpuMatKind, usize, usize); N_KINDS] = [
        (GpuMatKind::Q4, 592, 16),
        (GpuMatKind::Q4_0, 576, 64),
        (GpuMatKind::Q4_1, 640, 128),
        (GpuMatKind::Q5_0, 704, 64),
        (GpuMatKind::Q5K, 720, 16),
        (GpuMatKind::I2S { scale: 0.7 }, 256, 0),
        (GpuMatKind::Q6, 840, 8),
        (GpuMatKind::Q8, 1096, 8),
        (GpuMatKind::Q3K, 456, 8),
        (GpuMatKind::Q2K, 336, 16),
        (GpuMatKind::IQ4XS, 552, 8),
        (GpuMatKind::IQ2XXS, 296, 8),
        (GpuMatKind::IQ2XS, 296, 8),
        (GpuMatKind::IQ2S, 328, 8),
        (GpuMatKind::IQ3XXS, 424, 8),
        (GpuMatKind::IQ3S, 456, 8),
        (GpuMatKind::Q8_0, 1088, 64),
        (GpuMatKind::Q5_1, 768, 128),
        (GpuMatKind::IQ4NL, 576, 64),
    ];

    fn random_tiles(rng: &mut Rng, n: usize, stride: usize, scales: usize) -> Vec<u8> {
        let mut tiles = Vec::new();
        for _ in 0..n {
            (0..scales / 2).for_each(|_| tiles.extend(rng.half()));
            (scales..stride).for_each(|_| tiles.push((rng.next() >> 9) as u8));
        }
        tiles
    }

    /// On every card, the kernels that take tokens grouped by expert must give what each expert alone gives. The
    /// steps around them are compared with the processor in `tests/moe_tests.rs`.
    #[test]
    fn experts_equal_one_by_one() {
        let Some(api) = OpenClApi::load() else { return };
        for dev in list_gpu_devices_with_api(&api) {
            // SAFETY: every buffer is as large as the kernels need, and all are released with the context at exit.
            unsafe {
                expert_matrices(&api, dev.device_id, &dev.name);
            }
        }
    }

    unsafe fn expert_matrices(api: &OpenClApi, dev: ClDeviceId, name: &str) {
        let (ctx, q, _, kernels) = init_opencl_context(api, dev, &[(64, 2, None)], false, true, &[true; N_KINDS]).unwrap();
        let moe = kernels.moe.as_ref().unwrap();
        let (mut rng, mut used) = (Rng(11), 0usize);
        let (rows, bpr, experts, tokens) = (148usize, 2usize, 3usize, 20usize);
        let x: Vec<f32> = (0..tokens * bpr * 256).map(|i| if i % 256 == 9 { 127.0 } else { (rng.float() * 127.0).round() }).collect();
        let xb = alloc_copy_f32(api, ctx, &x, &mut used).unwrap();
        let ints = |v: &[u32], used: &mut usize| alloc_copy_bytes(api, ctx, &v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(), used).unwrap();
        // Expert, first slot, slots. The last task is empty.
        let tasks = [[2u32, 0, 5], [0, 5, 16], [1, 21, 1], [0, 0, 0]];
        let token_of: Vec<u32> = (0..22).map(|_| rng.next() % tokens as u32).collect();
        let (many_t, many_k) = (ints(&token_of, &mut used), ints(tasks.as_flattened(), &mut used));
        let one = [[1u32, 0, 1], [2, 1, 1]];
        let (one_t, one_k) = (ints(&[3, 7], &mut used), ints(one.as_flattened(), &mut used));
        for (kind, stride, scales) in FORMATS.into_iter().filter(|f| !matches!(f.0, GpuMatKind::I2S { .. })) {
            let per = rows / 4 * bpr;
            let tiles = random_tiles(&mut rng, per * experts, stride, scales);
            let mat = GpuMatrix { kind, rows, bpr, tile_stride: stride, buf: alloc_copy_bytes(api, ctx, &tiles, &mut used).unwrap() };
            let alone: Vec<Vec<f32>> = tiles
                .chunks(per * stride)
                .map(|t| {
                    let m = GpuMatrix { kind, rows, bpr, tile_stride: stride, buf: alloc_copy_bytes(api, ctx, t, &mut used).unwrap() };
                    let out = alloc_rw(api, ctx, tokens * rows * 4, &mut used).unwrap();
                    enqueue_matmul(api, q, &kernels, &m, &xb, &out, tokens, 0, rows);
                    read(api, q, &out, tokens * rows)
                })
                .collect();
            let dot = kernels.dot.as_ref().filter(|d| !d.expert[kind.index()][0].is_null());
            for (b, tasks, tok, tb, kb) in [(tokens, &tasks[..], &token_of[..], &many_t, &many_k), (1, &one[..], &[3u32, 7][..], &one_t, &one_k)] {
                for whole in [false, true] {
                    let out = alloc_rw(api, ctx, 22 * 160 * 4, &mut used).unwrap();
                    match dot {
                        Some(d) if whole => {
                            let quant = alloc_quant(api, ctx, tokens, bpr * 256, &mut used).unwrap();
                            enqueue_quant(api, q, d, &xb, &quant, bpr, tokens);
                            enqueue_expert_dot(api, q, d.expert[kind.index()][usize::from(b > 1)], &mat, &quant, &out, 160, tb, kb, tasks.len(), b);
                        }
                        _ => enqueue_expert_float(api, q, moe, &mat, &xb, &out, 160, tb, kb, tasks.len(), b),
                    }
                    let got = read(api, q, &out, 22 * 160);
                    for t in tasks {
                        for s in t[1]..t[1] + t[2] {
                            let (s, token) = (s as usize, tok[s as usize] as usize);
                            let want = &alone[t[0] as usize][token * rows..(token + 1) * rows];
                            assert_near(want, &got[s * 160..s * 160 + rows], 2e-5, &format!("{name}, {}, {b} tokens, expert {}, slot {s}, whole {whole}", GPU_FORMATS[kind.index()].0, t[0]));
                        }
                    }
                }
            }
        }
    }

    /// Every format, from the bytes of a file to the product on the card, against the weights as `gguf` reads them.
    #[test]
    fn formats_give_the_weights_of_the_file() {
        use GgmlType::*;
        let Some(api) = OpenClApi::load() else { return };
        for dev in list_gpu_devices_with_api(&api) {
            // SAFETY: every buffer is as large as the kernels need, and all are released with the context at exit.
            unsafe {
                let (ctx, q, _, kernels) = init_opencl_context(&api, dev.device_id, &[(64, 2, None)], false, false, &[true; N_KINDS]).unwrap();
                let (mut rng, mut used) = (Rng(5), 0usize);
                let (rows, cols) = (22usize, 512usize);
                let x: Vec<f32> = (0..cols).map(|_| rng.float()).collect();
                let xb = alloc_copy_f32(&api, ctx, &x, &mut used).unwrap();
                let out = alloc_rw(&api, ctx, 32 * 4, &mut used).unwrap();
                for t in [Q4_0, Q4_1, Q5_0, Q5_1, IQ4NL, Q4K, Q5K, Q6K, Q3K, Q2K, IQ4XS, IQ2XXS, IQ2XS, IQ2S, IQ3XXS, IQ3S, Q8_0] {
                    let (values, bytes) = t.block_geometry();
                    let mut raw: Vec<u8> = (0..rows * cols / values * bytes).map(|_| (rng.next() >> 9) as u8).collect();
                    for b in raw.chunks_exact_mut(bytes) {
                        // Where the halves of a block are.
                        let halves: &[usize] = match t {
                            Q6K => &[208],
                            Q3K => &[108],
                            Q2K => &[80, 82],
                            Q4K | Q5K | Q4_1 | Q5_1 => &[0, 2],
                            _ => &[0],
                        };
                        halves.iter().for_each(|&at| b[at..at + 2].copy_from_slice(&rng.half()));
                    }
                    let mut w = vec![0f32; rows * cols];
                    crate::gguf::dequantize_row_slice(&raw, t, &mut w);
                    let want: Vec<f32> = w.chunks(cols).map(|w| w.iter().zip(&x).map(|(w, x)| w * x).sum()).collect();
                    let tiles = match t {
                        IQ2XXS => TiledMatrix::pack_iq2_tiles_from_raw::<0, 64>(&raw, rows, cols),
                        IQ2XS => TiledMatrix::pack_iq2_tiles_from_raw::<1, 72>(&raw, rows, cols),
                        IQ2S => TiledMatrix::pack_iq2_tiles_from_raw::<2, 80>(&raw, rows, cols),
                        IQ3XXS => TiledMatrix::pack_iq3_tiles_from_raw::<false>(&raw, rows, cols),
                        IQ3S => TiledMatrix::pack_iq3_tiles_from_raw::<true>(&raw, rows, cols),
                        _ => TiledMatrix::from_gguf_raw(&raw, t, rows, cols, false),
                    };
                    let mat = upload_tiled_matrix(&api, ctx, &kernels, &tiles, &mut used).unwrap();
                    assert_eq!(Some(mat.buf.bytes), card_bytes(t, rows, cols, false), "{t:?}");
                    enqueue_matmul(&api, q, &kernels, &mat, &xb, &out, 1, 0, rows);
                    assert_near(&want, &read(&api, q, &out, rows), 2e-5, &format!("{}, {t:?}", dev.name));
                }
            }
        }
    }

    /// On every card of this computer, many tokens at once must give what one token at a time gives.
    #[test]
    fn many_tokens_equal_one_by_one() {
        let Some(api) = OpenClApi::load() else { return };
        for dev in list_gpu_devices_with_api(&api) {
            // SAFETY: every buffer is as large as the kernels need, and all are released with the context at exit.
            unsafe { matmul_and_attention(&api, dev.device_id, &dev.name) }
        }
    }

    /// The past in 8 bits: the card writes what `quantize_kv_q8` gives, and all three kinds of attention read it as they
    /// read the same values in 16 bits.
    #[test]
    fn past_in_8_bits_like_16() {
        let Some(api) = OpenClApi::load() else { return };
        let (hd, heads, kv_heads, b, start) = (64usize, 4usize, 2usize, 40usize, 300usize);
        let (q_dim, kv_dim, stride, rows) = (heads * hd, kv_heads * hd, heads * hd + 32, start + b);
        let shape = AttnShape { heads, hd, kv_dim, scale: 0.125, window: NO_WINDOW, out_stride: stride };
        let mut rng = Rng(11);
        let queries: Vec<f32> = (0..b * q_dim).map(|_| rng.float() * 3.0).collect();
        // Groups of 32 of very different size, and one of zeros.
        let past = |rng: &mut Rng| -> Vec<f32> {
            (0..rows * kv_dim).map(|i| rng.float() * [1.0, 0.02, 0.0, 9.0][i / 32 % 4]).collect()
        };
        let (k, v) = (past(&mut rng), past(&mut rng));
        let small = |x: &[f32]| {
            let (mut bytes, mut scales) = (vec![0i8; x.len()], vec![0f32; x.len() / 32]);
            quantize_kv_q8(x, &mut bytes, &mut scales);
            let half: Vec<u8> = bytes.iter().enumerate().flat_map(|(i, &q)| f32_to_f16(q as f32 * scales[i / 32]).to_le_bytes()).collect();
            let all: Vec<u8> = bytes.iter().map(|&q| q as u8).chain(scales.iter().flat_map(|s| s.to_le_bytes())).collect();
            (all, half)
        };
        let ((k8, _), (v8, _)) = (small(&k), small(&v));
        // For reading: bytes times a power of two, which both forms hold without rounding.
        let exact = |rng: &mut Rng| -> Vec<f32> {
            (0..rows * kv_dim)
                .map(|i| if i % 32 == 5 { 127.0 } else { (rng.float() * 127.0).round() } * [1.0 / 128.0, 1.0 / 4096.0, 0.0, 1.0 / 16.0][i / 32 % 4])
                .collect()
        };
        let ((ek8, ek16), (ev8, ev16)) = (small(&exact(&mut rng)), small(&exact(&mut rng)));
        for dev in list_gpu_devices_with_api(&api) {
            let name = &dev.name;
            let mut got: Vec<Vec<Vec<f32>>> = Vec::new();
            for (kv8, k_bytes, v_bytes) in [(None, &ek16, &ev16), (Some(rows * kv_dim), &ek8, &ev8)] {
                // SAFETY: every buffer is as large as the kernels need, and all are released with the context at exit.
                unsafe {
                    let (ctx, q, _, kernels) = init_opencl_context(&api, dev.device_id, &[(hd, 2, kv8)], false, false, &[false; N_KINDS]).unwrap();
                    let kernels = &kernels.attn[0];
                    let mut n = 0;
                    let qb = alloc_copy_f32(&api, ctx, &queries, &mut n).unwrap();
                    let kb = alloc_copy_bytes(&api, ctx, k_bytes, &mut n).unwrap();
                    let vb = alloc_copy_bytes(&api, ctx, v_bytes, &mut n).unwrap();
                    let out = alloc_rw(&api, ctx, b * stride * 4, &mut n).unwrap();
                    let parts = alloc_rw(&api, ctx, FEW * ATTN_SEGS * (q_dim + 2 * heads) * 4, &mut n).unwrap();
                    enqueue_attn_one(&api, q, kernels, [&qb, &kb, &vb, &parts, &out], &shape, start + 1, FEW);
                    let one = read(&api, q, &out, FEW * stride);
                    enqueue_attn_batch(&api, q, kernels, [&qb, &kb, &vb, &out], &shape, start, b);
                    let many = read(&api, q, &out, b * stride);
                    enqueue_attn_plain(&api, q, kernels, [&qb, &kb, &vb, &out], &shape, start, b);
                    got.push(vec![one, many, read(&api, q, &out, b * stride)]);
                    if kv8.is_none() {
                        continue;
                    }

                    // No norm, no bias, a turn by 0: the keys and values are stored as they come.
                    let kr = kernels.qk_rope_kv;
                    let new = (alloc_copy_f32(&api, ctx, &k[start * kv_dim..], &mut n).unwrap(), alloc_copy_f32(&api, ctx, &v[start * kv_dim..], &mut n).unwrap());
                    let cos = alloc_copy_f32(&api, ctx, &vec![1.0; rows * hd / 2], &mut n).unwrap();
                    let sin = alloc_copy_f32(&api, ctx, &vec![0.0; rows * hd / 2], &mut n).unwrap();
                    let (ks, vs) = (alloc_copy_bytes(&api, ctx, &vec![7u8; k8.len()], &mut n).unwrap(), alloc_copy_bytes(&api, ctx, &vec![7u8; k8.len()], &mut n).unwrap());
                    for (i, m) in [&qb, &new.0, &new.1, &cos, &cos, &cos, &cos, &cos, &cos, &sin, &ks, &vs].into_iter().enumerate() {
                        set_arg(&api, kr, i as u32, &m.mem);
                    }
                    for (i, x) in [heads, kv_heads, hd, start, b].into_iter().enumerate() {
                        set_arg(&api, kr, 12 + i as u32, &(x as u32));
                    }
                    set_arg(&api, kr, 17, &1e-6f32);
                    (18..28).for_each(|i| set_arg(&api, kr, i, &0u32));
                    set_arg(&api, kr, 24, &(hd as u32));
                    enqueue_2d(&api, q, kr, (heads + kv_heads) * hd, b, hd, 1);
                    for (what, buf, x, want) in [("keys", &ks, &k, &k8), ("values", &vs, &v, &v8)] {
                        let bytes: Vec<u8> = read(&api, q, buf, k8.len() / 4).iter().flat_map(|f| f.to_bits().to_le_bytes()).collect();
                        let (vals, all) = (start * kv_dim..rows * kv_dim, rows * kv_dim);
                        assert!(bytes[..start * kv_dim].iter().all(|&b| b == 7), "{name}: {what} before the new ones were changed");
                        for i in vals {
                            let scale = |b: &[u8]| f32::from_le_bytes(b[all + i / 32 * 4..][..4].try_into().unwrap());
                            assert!((bytes[i] as i8 as i32 - want[i] as i8 as i32).abs() <= 1, "{name}: {what} {i}: {} for {}", bytes[i] as i8, want[i] as i8);
                            assert!((scale(&bytes) - scale(want)).abs() <= 1e-6 * scale(want), "{name}: scale of {what} {i}");
                            assert!((bytes[i] as i8 as f32 * scale(&bytes) - x[i]).abs() <= 0.51 * scale(want) + 1e-12, "{name}: {what} {i}");
                        }
                    }
                }
            }
            for (kind, (a, b)) in ["one", "many", "plain"].iter().zip(got[0].iter().zip(&got[1])) {
                assert_near(a, b, 2e-5, &format!("{name}, attention {kind}, past in 8 bits"));
            }
        }
    }

    /// `auto` takes only cards of makers BeeBit was tried on; asked for by hand, the others work too, after the tested ones.
    #[test]
    fn auto_takes_only_tested_cards() {
        let card = |vendor: &str, gb: u64, own: bool| GpuDeviceInfo {
            index: 0,
            name: vendor.into(),
            vendor: vendor.into(),
            vram_bytes: gb << 30,
            max_alloc_bytes: gb << 28,
            compute_units: 8,
            max_wg_size: 256,
            is_unified_memory: !own,
            device_id: ptr::null_mut(),
        };
        let (amd, nv) = (card("Advanced Micro Devices, Inc.", 16, true), card("NVIDIA Corporation", 8, true));
        assert!(!amd.allowed(GpuLayersMode::Auto) && amd.allowed(GpuLayersMode::All) && amd.allowed(GpuLayersMode::Exact(3)));
        assert!(nv.allowed(GpuLayersMode::Auto) && card("Intel(R) Corporation", 8, true).allowed(GpuLayersMode::Auto));
        assert!(!card("Intel(R) Corporation", 8, false).allowed(GpuLayersMode::All));
        assert!(nv.rank() > amd.rank());
    }

    /// The measurement of `auto` runs in both of its formats on every card (0 would mean that the card failed).
    #[test]
    fn speed_probe_gives_numbers() {
        let Some(api) = OpenClApi::load() else { return };
        let pool = SubCorePool::new(2);
        for dev in list_gpu_devices_with_api(&api) {
            unsafe {
                let mut used = [false; N_KINDS];
                used[GpuMatKind::Q4.index()] = true;
                used[GpuMatKind::I2S { scale: 1.0 }.index()] = true;
                let (ctx, q, program, kernels) = init_opencl_context(&api, dev.device_id, &[(64, 2, None)], false, false, &used).unwrap();
                for ternary in [false, true] {
                    let (card, cpu) = benchmark_gpu_vs_cpu_probe(&api, ctx, q, &kernels, &pool, ternary);
                    assert!(card > 0.0 && cpu > 0.0, "{}, ternary {ternary}: card {card} GB/s, processor {cpu} GB/s", dev.name);
                }
                // A card that gave an error is not "very fast".
                api.fault.store(-5, Ordering::Relaxed);
                assert_eq!(benchmark_gpu_vs_cpu_probe(&api, ctx, q, &kernels, &pool, false).0, 0.0, "{}", dev.name);
                api.fault.store(0, Ordering::Relaxed);
                kernels.release(&api);
                let _ = (api.clReleaseProgram)(program);
                let _ = (api.clReleaseCommandQueue)(q);
                let _ = (api.clReleaseContext)(ctx);
            }
        }
    }

    /// Layers with a window: all three kinds of attention give what the formula gives, before the window is full and after,
    /// for a small head and for the shapes of Muse (16 queries share a head of the past) and Gemma 3 (heads of 256).
    #[test]
    fn windows_like_the_formula() {
        let Some(api) = OpenClApi::load() else { return };
        for dev in list_gpu_devices_with_api(&api) {
            for (hd, heads, kv_heads) in [(64usize, 4usize, 2usize), (128, 32, 2), (256, 4, 1), (256, 8, 4), (512, 8, 1), (512, 16, 1)] {
                // The largest Gemma 3 has another factor than the square root of its head size.
                let scale = 0.9 / (hd as f32).sqrt();
                let (q_dim, kv_dim, stride, share) = (heads * hd, kv_heads * hd, heads * hd + 32, heads / kv_heads);
                let mut rng = Rng(5);
                let mut half = || 0x3800u16 + (rng.next() % 0x800) as u16 + ((rng.next() & 1) << 15) as u16;
                let (k, v): (Vec<u16>, Vec<u16>) = (0..400 * kv_dim).map(|_| (half(), half())).unzip();
                let queries: Vec<f32> = (0..40 * q_dim).map(|_| rng.float() * 3.0).collect();
                let bytes = |x: &[u16]| x.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>();
                let floats = |x: &[u16]| x.iter().map(|&h| crate::gguf::f16_to_f32(h)).collect::<Vec<f32>>();
                let (kf, vf) = (floats(&k), floats(&v));
                let formula = |start: usize, window: usize, b: usize| -> Vec<f32> {
                    let mut out = vec![0f32; b * stride];
                    for tok in 0..b {
                        for h in 0..heads {
                            let (query, end) = (&queries[tok * q_dim + h * hd..][..hd], start + tok + 1);
                            let row = |x: &[f32], t: usize| x[t * kv_dim + h / share * hd..][..hd].to_vec();
                            let from = end.saturating_sub(window);
                            let score: Vec<f64> = (from..end).map(|t| row(&kf, t).iter().zip(query).map(|(a, b)| (a * b) as f64).sum::<f64>() * scale as f64).collect();
                            let top = score.iter().fold(f64::MIN, |a, &b| a.max(b));
                            let w: Vec<f64> = score.iter().map(|s| (s - top).exp()).collect();
                            let sum: f64 = w.iter().sum();
                            let mut acc = vec![0f64; hd];
                            for (t, w) in (from..end).zip(&w) {
                                acc.iter_mut().zip(row(&vf, t)).for_each(|(a, v)| *a += w / sum * v as f64);
                            }
                            out[tok * stride + h * hd..][..hd].iter_mut().zip(&acc).for_each(|(o, a)| *o = *a as f32);
                        }
                    }
                    out
                };
                // SAFETY: every buffer is as large as the kernels need, and all are released with the context at exit.
                unsafe {
                    let (ctx, q, _, kernels) = init_opencl_context(&api, dev.device_id, &[(hd, share, None)], true, false, &[false; N_KINDS]).unwrap();
                    let kernels = &kernels.attn[0];
                    let mut n = 0;
                    let qb = alloc_copy_f32(&api, ctx, &queries, &mut n).unwrap();
                    let kb = alloc_copy_bytes(&api, ctx, &bytes(&k), &mut n).unwrap();
                    let vb = alloc_copy_bytes(&api, ctx, &bytes(&v), &mut n).unwrap();
                    let out = alloc_rw(&api, ctx, 40 * stride * 4, &mut n).unwrap();
                    let parts = alloc_rw(&api, ctx, FEW * ATTN_SEGS * (q_dim + 2 * heads) * 4, &mut n).unwrap();
                    for (start, window) in [(0usize, 7usize), (90, 100), (300, 5), (300, 131), (300, 150), (300, NO_WINDOW)] {
                        let what = format!("{}, {heads} heads of {hd}, {start} before, window {window}", dev.name);
                        let want = formula(start, window, 40);
                        let shape = AttnShape { heads, hd, kv_dim, scale, window, out_stride: stride };
                        if hd <= 256 {
                            enqueue_attn_plain(&api, q, kernels, [&qb, &kb, &vb, &out], &shape, start, 40);
                            assert_near(&want, &read(&api, q, &out, 40 * stride), 2e-5, &format!("plain, {what}"));
                        } else {
                            enqueue_attn_one(&api, q, kernels, [&qb, &kb, &vb, &parts, &out], &shape, start + 1, 40);
                            assert_near(&want, &read(&api, q, &out, 40 * stride), 2e-5, &format!("all, {what}"));
                        }
                        if !kernels.attn_batch.is_null() {
                            enqueue_attn_batch(&api, q, kernels, [&qb, &kb, &vb, &out], &shape, start, 40);
                            assert_near(&want, &read(&api, q, &out, 40 * stride), 1e-3, &format!("many, {what}"));
                        }
                        if !kernels.attn_one.is_null() {
                            enqueue_attn_one(&api, q, kernels, [&qb, &kb, &vb, &parts, &out], &shape, start + 1, FEW);
                            assert_near(&want[..FEW * stride], &read(&api, q, &out, FEW * stride), 2e-5, &format!("few, {what}"));
                        }
                    }
                    eprintln!("{}: {heads} heads of {hd}: many {}, few {}", dev.name, !kernels.attn_batch.is_null(), !kernels.attn_one.is_null());
                }
            }
        }
    }

    unsafe fn matmul_and_attention(api: &OpenClApi, dev: ClDeviceId, name: &str) {
        let hd = 64usize;
        let (ctx, q, _, kernels) = init_opencl_context(api, dev, &[(hd, 2, None)], true, false, &[true; N_KINDS]).unwrap();
        // An error in their text would only turn them off. NVIDIA cards before 2016 (sm_61) fail here for a good reason.
        assert_eq!(kernels.dot.is_some(), name.contains("NVIDIA") || name.contains("Tesla"), "{name}: whole-number kernels");
        let (mut rng, mut used) = (Rng(7), 0usize);
        let (rows, bpr) = (150usize, 2usize);
        // Whole numbers with 127 in every block of 256: turning them into 8 bits loses nothing.
        let x: Vec<f32> = (0..70 * bpr * 256).map(|i| if i % 256 == 9 { 127.0 } else { (rng.float() * 127.0).round() }).collect();
        for (kind, stride, scales) in FORMATS {
            let tiles = random_tiles(&mut rng, rows.div_ceil(4) * bpr, stride, scales);
            let mat = GpuMatrix { kind, rows, bpr, tile_stride: stride, buf: alloc_copy_bytes(api, ctx, &tiles, &mut used).unwrap() };
            let out = alloc_rw(api, ctx, 70 * 160 * 4, &mut used).unwrap();
            let one = alloc_rw(api, ctx, 160 * 4, &mut used).unwrap();
            let mut want = Vec::new();
            for tok in x.chunks(bpr * 256) {
                let xb = alloc_copy_f32(api, ctx, tok, &mut used).unwrap();
                enqueue_matmul(api, q, &kernels, &mat, &xb, &one, 1, 0, rows);
                want.extend(read(api, q, &one, rows));
            }
            let xb = alloc_copy_f32(api, ctx, &x, &mut used).unwrap();
            let dot = kernels.dot.as_ref().filter(|d| !d.few[kind.index()][0].is_null());
            for (b, whole) in [1usize, 2, 9, 40, 64, 70].into_iter().flat_map(|b| [(b, false), (b, true)]) {
                match dot {
                    Some(d) if whole => {
                        let quant = alloc_quant(api, ctx, 70, bpr * 256, &mut used).unwrap();
                        enqueue_quant(api, q, d, &xb, &quant, bpr, b);
                        enqueue_dot(api, q, d, &mat, &quant, &out, b, 0, 160);
                        enqueue_dot(api, q, d, &mat, &quant, &out, b, 1, 160);
                    }
                    _ => {
                        enqueue_matmul(api, q, &kernels, &mat, &xb, &out, b, 0, 160);
                        enqueue_matmul(api, q, &kernels, &mat, &xb, &out, b, 1, 160);
                    }
                }
                let got = read(api, q, &out, b * 160);
                for (tok, w) in want.chunks(rows).take(b).enumerate() {
                    let w: Vec<f32> = w.iter().map(|v| v * 2.0).collect();
                    assert_near(&w, &got[tok * 160..tok * 160 + rows], 2e-5, &format!("{name}, {}, {b} tokens, token {tok}, whole {whole}", GPU_FORMATS[kind.index()].0));
                }
            }
        }

        // A few tokens: the same bits as each alone.
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let x: Vec<f32> = (0..FEW * bpr * 256).map(|_| rng.float() * 3.0).collect();
        let xb = alloc_copy_f32(api, ctx, &x, &mut used).unwrap();
        let quant = alloc_quant(api, ctx, FEW, bpr * 256, &mut used).unwrap();
        for (d, (kind, stride, scales)) in FORMATS.into_iter().filter_map(|f| kernels.dot.as_ref().filter(|d| !d.few[f.0.index()][0].is_null()).map(|d| (d, f))) {
            let tiles = random_tiles(&mut rng, rows.div_ceil(4) * bpr, stride, scales);
            let mat = GpuMatrix { kind, rows, bpr, tile_stride: stride, buf: alloc_copy_bytes(api, ctx, &tiles, &mut used).unwrap() };
            let out = alloc_rw(api, ctx, FEW * 160 * 4, &mut used).unwrap();
            let run = |x: &GpuBuf, b: usize| {
                enqueue_quant(api, q, d, x, &quant, bpr, b);
                enqueue_dot(api, q, d, &mat, &quant, &out, b, 0, 160);
                enqueue_dot(api, q, d, &mat, &quant, &out, b, 1, 160);
                read(api, q, &out, b * 160)
            };
            let alone: Vec<Vec<f32>> = x.chunks(bpr * 256).map(|x| run(&alloc_copy_f32(api, ctx, x, &mut 0).unwrap(), 1)[..rows].to_vec()).collect();
            for b in 2..=FEW {
                for (tok, got) in run(&xb, b).chunks(160).enumerate() {
                    assert_eq!(bits(&got[..rows]), bits(&alone[tok]), "{name}, {}, token {tok} of {b}", GPU_FORMATS[kind.index()].0);
                }
            }
        }

        let (heads, kv_heads, start) = (4usize, 2usize, 300usize);
        let (q_dim, kv_dim, stride) = (heads * hd, kv_heads * hd, heads * hd + 32);
        let shape = AttnShape { heads, hd, kv_dim, scale: 0.125, window: NO_WINDOW, out_stride: stride };
        let queries: Vec<f32> = (0..70 * q_dim).map(|_| rng.float() * 3.0).collect();
        let halves = |rng: &mut Rng| -> Vec<u8> {
            (0..400 * kv_dim).flat_map(|_| ((0x3800u16 + (rng.next() % 0x800) as u16) | ((rng.next() & 1) << 15) as u16).to_le_bytes()).collect()
        };
        let qb = alloc_copy_f32(api, ctx, &queries, &mut used).unwrap();
        let kb = alloc_copy_bytes(api, ctx, &halves(&mut rng), &mut used).unwrap();
        let vb = alloc_copy_bytes(api, ctx, &halves(&mut rng), &mut used).unwrap();
        let kernels = &kernels.attn[0];
        assert!(!kernels.attn_batch.is_null());
        // The past of 384 keys is cut in 3 stretches, one of 385 in 4.
        let few = |first: usize, b: usize| {
            let mut n = 0;
            let qb = alloc_copy_f32(api, ctx, &queries[first * q_dim..(first + b) * q_dim], &mut n).unwrap();
            let out = alloc_rw(api, ctx, b * stride * 4, &mut n).unwrap();
            let parts = alloc_rw(api, ctx, b * ATTN_SEGS * (q_dim + 2 * heads) * 4, &mut n).unwrap();
            enqueue_attn_one(api, q, kernels, [&qb, &kb, &vb, &parts, &out], &shape, 381 + first, b);
            read(api, q, &out, b * stride)
        };
        let alone: Vec<f32> = (0..FEW).flat_map(|t| few(t, 1)).collect();
        for b in 2..=FEW {
            assert_eq!(bits(&few(0, b)), bits(&alone[..b * stride]), "{name}, attention, {b} tokens in a small step");
        }
        for b in [1usize, 2, 33, 70] {
            let run = |k: ClKernel| {
                let mut n = 0;
                let out = alloc_rw(api, ctx, b * stride * 4, &mut n).unwrap();
                if k == kernels.attn_one {
                    let parts = alloc_rw(api, ctx, ATTN_SEGS * (q_dim + 2 * heads) * 4, &mut n).unwrap();
                    enqueue_attn_one(api, q, kernels, [&qb, &kb, &vb, &parts, &out], &shape, start + 1, b);
                    return read(api, q, &out, stride);
                }
                let f = if k == kernels.attn_batch { enqueue_attn_batch } else { enqueue_attn_plain };
                f(api, q, kernels, [&qb, &kb, &vb, &out], &shape, start, b);
                read(api, q, &out, b * stride)
            };
            let new = if b == 1 { kernels.attn_one } else { kernels.attn_batch };
            // Many tokens keep their queries in 16 bits, as the past is kept.
            assert_near(&run(kernels.gqa_attn), &run(new), if b == 1 { 2e-5 } else { 1e-3 }, &format!("{name}, attention, {b} tokens"));
        }
    }
}
