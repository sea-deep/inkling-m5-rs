use serde::Serialize;
use std::ffi::{CStr, c_char, c_int, c_long, c_void};
use std::process::Command;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize)]
pub struct TelemetrySnapshot {
    pub timestamp_s: f64,
    pub swap_used_mb: f64,
    pub swap_total_mb: f64,
    pub swapins: u64,
    pub swapouts: u64,
    pub memory_pressure: i32,
    pub memorystatus_level: i32,
    pub thermal_code: i64,
    pub thermal_label: String,
    pub cpu_brand: String,
    pub mem_total_gb: f64,
}

fn sysctl_i32(name: &str) -> i32 {
    let Ok(cname) = std::ffi::CString::new(name) else {
        return -1;
    };
    let mut val: c_int = 0;
    let mut size = std::mem::size_of::<c_int>();
    let rc = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            (&mut val as *mut c_int).cast::<c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 { val } else { -1 }
}

fn sysctl_u64(name: &str) -> u64 {
    let Ok(cname) = std::ffi::CString::new(name) else {
        return 0;
    };
    let mut val: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    let rc = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            (&mut val as *mut u64).cast::<c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 { val } else { 0 }
}

fn sysctl_string(name: &str) -> String {
    let Ok(cname) = std::ffi::CString::new(name) else {
        return String::new();
    };
    let mut size: usize = 0;
    let rc = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            std::ptr::null_mut(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || size == 0 {
        return String::new();
    }
    let mut buf = vec![0u8; size];
    let rc2 = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            buf.as_mut_ptr().cast::<c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc2 != 0 {
        return String::new();
    }
    unsafe { CStr::from_ptr(buf.as_ptr().cast::<c_char>()) }
        .to_string_lossy()
        .into_owned()
}

#[repr(C)]
struct XswUsage {
    xsu_total: u64,
    xsu_avail: u64,
    xsu_used: u64,
    xsu_pagesize: u32,
    xsu_encrypted: bool,
}

fn query_swap_mb() -> (f64, f64) {
    let Ok(cname) = std::ffi::CString::new("vm.swapusage") else {
        return (-1.0, -1.0);
    };
    let mut usage = XswUsage {
        xsu_total: 0,
        xsu_avail: 0,
        xsu_used: 0,
        xsu_pagesize: 0,
        xsu_encrypted: false,
    };
    let mut size = std::mem::size_of::<XswUsage>();
    let rc = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            (&mut usage as *mut XswUsage).cast::<c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 {
        let mib = 1024.0 * 1024.0;
        (usage.xsu_used as f64 / mib, usage.xsu_total as f64 / mib)
    } else {
        (-1.0, -1.0)
    }
}

#[cfg(target_os = "macos")]
struct ThermalFfi {
    process_info: usize,
    sel_thermal_state: usize,
    msg_send_long: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_long,
}

#[cfg(target_os = "macos")]
static THERMAL_FFI: OnceLock<Option<ThermalFfi>> = OnceLock::new();

#[cfg(target_os = "macos")]
fn init_thermal_ffi() -> Option<ThermalFfi> {
    type ObjcGetClassFn = unsafe extern "C" fn(*const c_char) -> *mut c_void;
    type SelRegisterFn = unsafe extern "C" fn(*const c_char) -> *mut c_void;
    type ObjcMsgSendPtrFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void;
    type ObjcMsgSendLongFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_long;

    unsafe {
        let libobjc = libc::dlopen(c"/usr/lib/libobjc.A.dylib".as_ptr(), libc::RTLD_LAZY);
        let foundation = libc::dlopen(
            c"/System/Library/Frameworks/Foundation.framework/Foundation".as_ptr(),
            libc::RTLD_LAZY,
        );
        if libobjc.is_null() || foundation.is_null() {
            return None;
        }
        let get_class_sym = libc::dlsym(libobjc, c"objc_getClass".as_ptr());
        let sel_reg_sym = libc::dlsym(libobjc, c"sel_registerName".as_ptr());
        let msg_send_sym = libc::dlsym(libobjc, c"objc_msgSend".as_ptr());
        if get_class_sym.is_null() || sel_reg_sym.is_null() || msg_send_sym.is_null() {
            return None;
        }
        let get_class: ObjcGetClassFn = std::mem::transmute(get_class_sym);
        let sel_reg: SelRegisterFn = std::mem::transmute(sel_reg_sym);
        let msg_ptr: ObjcMsgSendPtrFn = std::mem::transmute(msg_send_sym);
        let msg_long: ObjcMsgSendLongFn = std::mem::transmute(msg_send_sym);

        let cls = get_class(c"NSProcessInfo".as_ptr());
        if cls.is_null() {
            return None;
        }
        let pi = msg_ptr(cls, sel_reg(c"processInfo".as_ptr()));
        if pi.is_null() {
            return None;
        }
        let sel_thermal = sel_reg(c"thermalState".as_ptr());
        Some(ThermalFfi {
            process_info: pi as usize,
            sel_thermal_state: sel_thermal as usize,
            msg_send_long: msg_long,
        })
    }
}

/// Read `NSProcessInfo.processInfo.thermalState` directly via cached Objective-C runtime FFI.
pub fn query_thermal_state() -> (i64, String) {
    #[cfg(target_os = "macos")]
    {
        if let Some(ffi) = THERMAL_FFI.get_or_init(init_thermal_ffi) {
            let code = unsafe {
                (ffi.msg_send_long)(ffi.process_info as *mut c_void, ffi.sel_thermal_state as *mut c_void)
            };
            let label = match code {
                0 => "nominal",
                1 => "fair",
                2 => "serious",
                3 => "critical",
                _ => "unknown",
            };
            return (code, label.to_string());
        }
    }
    (-1, "unknown".to_string())
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct VmStatistics64 {
    free_count: u32,
    active_count: u32,
    inactive_count: u32,
    wire_count: u32,
    zero_fill_count: u64,
    reactivations: u64,
    pageins: u64,
    pageouts: u64,
    faults: u64,
    cow_faults: u64,
    lookups: u64,
    hits: u64,
    purges: u64,
    purgeable_count: u32,
    speculative_count: u32,
    decompressions: u64,
    compressions: u64,
    swapins: u64,
    swapouts: u64,
    compressor_page_count: u32,
    throttled_count: u32,
    external_page_count: u32,
    internal_page_count: u32,
    total_uncompressed_pages_in_compressor: u64,
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn mach_host_self() -> u32;
    fn host_statistics64(host_priv: u32, flavor: c_int, host_info_out: *mut c_int, host_info_out_cnt: *mut u32) -> c_int;
}

fn query_vmstat_swaps() -> (u64, u64) {
    #[cfg(target_os = "macos")]
    {
        const HOST_VM_INFO64: c_int = 4;
        let mut stats: VmStatistics64 = unsafe { std::mem::zeroed() };
        let mut count = (std::mem::size_of::<VmStatistics64>() / std::mem::size_of::<c_int>()) as u32;
        let kr = unsafe {
            host_statistics64(
                mach_host_self(),
                HOST_VM_INFO64,
                (&mut stats as *mut VmStatistics64).cast::<c_int>(),
                &mut count,
            )
        };
        if kr == 0 {
            return (stats.swapins, stats.swapouts);
        }
    }
    let Ok(out) = Command::new("vm_stat").output() else {
        return (0, 0);
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let mut swapins = 0u64;
    let mut swapouts = 0u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("Swapins:") {
            swapins = rest.trim().trim_end_matches('.').parse().unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("Swapouts:") {
            swapouts = rest.trim().trim_end_matches('.').parse().unwrap_or(0);
        }
    }
    (swapins, swapouts)
}

pub fn take_snapshot() -> TelemetrySnapshot {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let (swap_used, swap_total) = query_swap_mb();
    let (swapins, swapouts) = query_vmstat_swaps();
    let (thermal_code, thermal_label) = query_thermal_state();
    let mem_bytes = sysctl_u64("hw.memsize");
    TelemetrySnapshot {
        timestamp_s: now,
        swap_used_mb: (swap_used * 100.0).round() / 100.0,
        swap_total_mb: (swap_total * 100.0).round() / 100.0,
        swapins,
        swapouts,
        memory_pressure: sysctl_i32("vm.memory_pressure"),
        memorystatus_level: sysctl_i32("kern.memorystatus_level"),
        thermal_code,
        thermal_label,
        cpu_brand: sysctl_string("machdep.cpu.brand_string"),
        mem_total_gb: (mem_bytes as f64 / 1e9 * 100.0).round() / 100.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telemetry_reads_apple_silicon() {
        let snap = take_snapshot();
        assert!(snap.mem_total_gb > 0.0);
        assert!(snap.thermal_code >= 0);
    }
}
