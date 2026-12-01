use serde::Serialize;
use std::ffi::{CStr, c_char, c_int, c_long, c_void};
use std::process::Command;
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

/// Read `NSProcessInfo.processInfo.thermalState` directly via Objective-C runtime FFI.
pub fn query_thermal_state() -> (i64, String) {
    #[cfg(target_os = "macos")]
    {
        type ObjcGetClassFn = unsafe extern "C" fn(*const c_char) -> *mut c_void;
        type SelRegisterFn = unsafe extern "C" fn(*const c_char) -> *mut c_void;
        type ObjcMsgSendPtrFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void;
        type ObjcMsgSendLongFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_long;

        unsafe {
            let libobjc = libc::dlopen(
                b"/usr/lib/libobjc.A.dylib\0".as_ptr().cast(),
                libc::RTLD_LAZY,
            );
            let foundation = libc::dlopen(
                b"/System/Library/Frameworks/Foundation.framework/Foundation\0"
                    .as_ptr()
                    .cast(),
                libc::RTLD_LAZY,
            );
            if !libobjc.is_null() && !foundation.is_null() {
                let get_class: ObjcGetClassFn = std::mem::transmute(libc::dlsym(
                    libobjc,
                    b"objc_getClass\0".as_ptr().cast(),
                ));
                let sel_reg: SelRegisterFn = std::mem::transmute(libc::dlsym(
                    libobjc,
                    b"sel_registerName\0".as_ptr().cast(),
                ));
                let msg_ptr: ObjcMsgSendPtrFn = std::mem::transmute(libc::dlsym(
                    libobjc,
                    b"objc_msgSend\0".as_ptr().cast(),
                ));
                let msg_long: ObjcMsgSendLongFn = std::mem::transmute(libc::dlsym(
                    libobjc,
                    b"objc_msgSend\0".as_ptr().cast(),
                ));

                let cls = get_class(b"NSProcessInfo\0".as_ptr().cast());
                if !cls.is_null() {
                    let pi = msg_ptr(cls, sel_reg(b"processInfo\0".as_ptr().cast()));
                    if !pi.is_null() {
                        let code =
                            msg_long(pi, sel_reg(b"thermalState\0".as_ptr().cast())) as i64;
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
            }
        }
    }
    (-1, "unknown".to_string())
}

fn query_vmstat_swaps() -> (u64, u64) {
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
