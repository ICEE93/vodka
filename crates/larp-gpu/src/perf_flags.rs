//! Environment-variable switches for making GPU memory ahead.
//! Every optimization defaults to ON; set `<FLAG>=0` or `<FLAG>=off` to
//! disable it for A/B testing without rebuilding. Each says its state once,
//! at info level.

use std::sync::OnceLock;

#[inline]
fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_on(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

/// Whether a flag's value leaves its optimization on: unset, or anything but
/// `0` / `off`. The value is trimmed first: `set LARP_UPLOAD_AHEAD=0 ` in a
/// `.cmd` keeps the space, and the switch must still turn the path off.
fn flag_on(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

/// `LARP_UPLOAD_SINGLEFLIGHT` (on by default; `0` to disable): of the threads that find no upload arena with room
/// (`texevents::upload_then`), one makes it and the others wait for it, not each their own (a
/// burst of 12 to 14 heaps of 128 MiB, 1.6 s of `CreateHeap`, nearly all let go again).
#[inline]
pub(crate) fn upload_singleflight() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_UPLOAD_SINGLEFLIGHT", "one upload arena made at a time")
}

/// `LARP_UPLOAD_AHEAD` (on by default; `0` to disable): the next upload arena of `texevents` is made
/// by `crate::ahead`'s thread when the current one is three quarters used, and a heap of `crate::heaps`
/// for upload memory is made ahead when no other has a 32 MiB piece free; emptied ones are kept.
#[inline]
pub(crate) fn upload_ahead() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_UPLOAD_AHEAD", "upload memory made ahead and kept")
}

/// `LARP_COPIES_PLACED` (on by default; `0` to disable): the card's copies of buffer
/// objects (`Shadow::uploaded_copy`) are placed with other copies in heaps of
/// `crate::ownedslab`, made ahead by `crate::ahead`'s thread, instead of each
/// a committed buffer made resident at a title thread's bind; and no copy's
/// heap is made on the thread that places a copy.
#[inline]
pub(crate) fn copies_placed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_COPIES_PLACED", "copies placed in heaps made ahead")
}

#[cfg(test)]
mod tests {
    use super::flag_on;
    use std::ffi::OsStr;

    #[test]
    fn memory_is_made_ahead_by_default() {
        assert!(flag_on(None));
        assert!(flag_on(Some(OsStr::new("1"))));
        assert!(!flag_on(Some(OsStr::new("0 "))));
        assert!(!flag_on(Some(OsStr::new(" Off "))));
    }
}
