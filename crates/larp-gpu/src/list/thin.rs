//! List calls that only write down their arguments (`LARP_DEFER_LISTS=1`);
//! what they mean is worked out by threads of ours, beside the title's.
//!
//! Why: the title's render workers spend most of their time inside our
//! translation of its list calls. An xperf at a heavy spot (12/07,
//! larp-r4-720p): six recording threads about 55% busy each, 72% of their
//! time inside larp and the driver below it, 28% in the title's own code;
//! the title's submitting thread hands them a phase of work and waits for
//! all of them (66% of its time), so the frame is that loop, while the rest
//! of a 36-thread processor sits idle. On the console such a call writes a
//! few words into the list's memory and the card reads them when the list
//! runs. So it is here now: a call appends its arguments (and copies of what
//! they point at) to a stream of words; threads of ours run the stream, call
//! by call and in order, through the list methods there were before, on a
//! list of ours ([`Recording::back`]) the title never sees. They begin while
//! the title still records (every [`CHUNK`] words are handed over), many
//! lists at a time. A submission waits until its lists are translated
//! (`crate::queue` takes the lists of ours in their place).
//!
//! The design is ReVictory's thin lists (`victory_gpu::list::thin`), made
//! for larp's lists without its line of submissions: the title's submitting
//! thread waits at its submission, and translates the list itself if no
//! thread of ours has begun it.
//!
//! What may be looked at later than before, and why that is all right: all
//! that the console's card looks at when the list runs (descriptor heaps,
//! tables, constants, upload memory, indirect arguments) must stay as it is
//! until the list has run. What D3D12 reads at the call is copied at the
//! call: the arrays and structures passed, and the render target, depth and
//! clear views, whose slots may be written again right after. What the
//! title's thread told us just before the call (a table it filled,
//! `crate::tablefill::noted`; a root view's size, `crate::rootsize`) is
//! taken at the call. A rewrite of a global block's table, once a frame,
//! first waits until what was handed over before it is translated
//! ([`drain`]): the rewrite puts a null entry there for a moment.
//!
//! A method not written down here still works: its function reaches the
//! list through `with_state` / `host_list`, which wait until the stream so
//! far is translated and give it the list of ours ([`for_external`]).
//!
//! `LARP_DEFER_LISTS=auto`: lists are written down, and whether threads of
//! ours or the title's own translate them is tried and chosen while the
//! title runs ([`adapt`]).
//!
//! Translating threads: the logical processors less two, at most 8 (the
//! best of 4, 8, 16 and 32 at a heavy spot; more contend inside
//! translation).

use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Words after which a stream is handed to the translating threads (384:
/// the best of 128, 384, 1024 and 4096 at a heavy spot).
const CHUNK: usize = 384;

fn chunk() -> usize {
    CHUNK
}

/// Translating threads with a lock of their own of each table ([`LOCKS`]);
/// more share the last.
const MOST_THREADS: usize = 32;

/// Whether list calls are only written down (`LARP_DEFER_LISTS=1`, with a
/// host device).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("LARP_DEFER_LISTS").ok().map(|v| v.trim().to_ascii_lowercase());
        let auto = asked.as_deref() == Some("auto");
        // Default ON in VODKA (benchmarked +6.8% city FPS, 100% GPU util); opt out via `LARP_DEFER_LISTS=0`/`off`.
        let enabled = match asked.as_deref() {
            Some("0" | "off" | "false" | "no") => false,
            _ => true,
        };
        if !enabled {
            return false;
        }
        // Asked for but no host device yet: said, so a tester does not take a run without it
        // for one with it (jfm1894 on #3863; every caller today comes after the device).
        if crate::host::host().is_none() {
            tracing::warn!(asked = asked.as_deref(), "LARP_DEFER_LISTS asked for before the host device was made: off for this run");
            return false;
        }
        let _ = AUTO.set(auto);
        start();
        true
    })
}

mod adapt;

/// `LARP_DEFER_LISTS=auto` ([`adapt`]).
static AUTO: OnceLock<bool> = OnceLock::new();
/// Whether threads of ours translate what is handed over now (always with
/// `LARP_DEFER_LISTS=1`; as [`adapt`] decides with `auto`).
static DEFERRING: AtomicBool = AtomicBool::new(true);
static ADAPT: Mutex<Option<adapt::Adapt>> = Mutex::new(None);

fn deferring() -> bool {
    DEFERRING.load(Relaxed)
}

/// A frame the title presented (`crate::host`'s meter): with
/// `LARP_DEFER_LISTS=auto`, tells [`adapt`], which may switch who translates.
pub(crate) fn frame(now: std::time::Instant) {
    if !AUTO.get().copied().unwrap_or(false) {
        return;
    }
    let mut adapt = held(&ADAPT);
    let adapt = adapt.get_or_insert_with(|| {
        tracing::info!("deferred lists (auto): trying threads of ours and the title's own in turn");
        adapt::Adapt::new(now)
    });
    let verdict = adapt.frame(now, crate::draw::drawn());
    DEFERRING.store(adapt.defer(), Relaxed);
    if let Some(v) = verdict {
        tracing::info!(
            ours = v.defer,
            pairs = v.pairs,
            ours_better_in = v.wins,
            score_ours_over_titles = format_args!("{:.3}", v.ratio),
            "deferred lists (auto): {} translate for the next {} s",
            if v.defer { "threads of ours" } else { "the title's threads" },
            adapt::HOLD.as_secs(),
        );
    }
}

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Calls COM `IUnknown::AddRef` (vtable slot 1) on a non-null object pointer.
///
/// # Safety
/// `ptr` must be null or point to a live COM `Object` whose vtable slot 1 is `AddRef`.
#[inline]
unsafe fn com_add_ref(ptr: This) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: every console/host COM object starts with a vtable pointer whose
    // slot 1 is `extern "system" fn(This) -> u32` (`AddRef`).
    let vtable = unsafe { (*ptr).table() };
    let add_ref: extern "system" fn(This) -> u32 = unsafe { std::mem::transmute(*vtable.add(1)) };
    add_ref(ptr);
}

/// Calls COM `IUnknown::Release` (vtable slot 2) on a non-null object pointer.
///
/// # Safety
/// `ptr` must match a prior [`com_add_ref`] call on a live COM `Object`.
#[inline]
unsafe fn com_release(ptr: This) {
    if ptr.is_null() {
        return;
    }
    let vtable = unsafe { (*ptr).table() };
    let release: extern "system" fn(This) -> u32 = unsafe { std::mem::transmute(*vtable.add(2)) };
    release(ptr);
}

fn release_refs(refs: Vec<usize>) {
    for ptr in refs {
        // SAFETY: every entry came from `Front::retain`, which called `com_add_ref`.
        unsafe { com_release(ptr as This) };
    }
}

/// What a title list keeps: the recording being written and its words not
/// handed over yet.
#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    words: Vec<u64>,
    /// COM objects (`Pipeline`, `Resource`, `Heap`, `Signature`, ...) referenced
    /// by `words` that have been `AddRef`d on the title thread and will move
    /// into [`Recording`]'s `inner.refs` at [`Self::hand_over`].
    refs: Vec<usize>,
    /// Direct-mapped cache of COM objects already retained for the current
    /// recording (avoids redundant `AddRef`/`Release` atomics on repeated
    /// binds of PSOs, descriptor heaps, buffers, and textures).
    retained_cache: [usize; 32],
    closed: bool,
    submitted: bool,
    /// Blocks [`allocate_upload`] handed out while nothing was recorded (the
    /// list closed): kept until the next reset, as without the deferral.
    unrecorded: Vec<Vec<u8>>,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Front {
    /// Pins a COM object pointer (`Pipeline`, `Resource`, `Heap`, `Signature`, ...)
    /// until this recording finishes translating or drops, preventing UAF on
    /// `larp-list-*` translator threads if the title frees the object early.
    #[inline]
    fn retain(&mut self, ptr: This) {
        if self.closed || self.recording.is_none() || ptr.is_null() {
            return;
        }
        let addr = ptr as usize;
        // Shift out 16-byte COM allocation alignment and take the top 5 bits of
        // a Knuth multiplicative hash for a 32-entry direct-mapped cache.
        let slot = (((addr >> 4) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 59) as usize;
        if self.retained_cache[slot] == addr {
            return;
        }
        // SAFETY: title is actively passing this COM pointer into a list call.
        unsafe { com_add_ref(ptr) };
        self.refs.push(addr);
        self.retained_cache[slot] = addr;
    }

    /// Lets go of the recording there is: one never submitted is not run
    /// any further (its calls are passed over).
    fn leave(&mut self) {
        if let Some(recording) = self.recording.take()
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
        }
        self.words.clear();
        self.retained_cache.fill(0);
        if !self.refs.is_empty() {
            for &ptr in &self.refs {
                // SAFETY: every entry came from `Front::retain`, which called `com_add_ref`.
                unsafe { com_release(ptr as This) };
            }
            self.refs.clear();
            if self.refs.capacity() > 1024 {
                self.refs.shrink_to(256);
            }
        }
    }

    /// Begins a recording, with `pipeline` bound.
    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        self.leave();
        let recording = Arc::new(Recording::new(kind));
        self.recording = Some(recording);
        self.unrecorded.clear();
        self.closed = false;
        self.submitted = false;
        self.retain(pipeline);
        self.put(RESET, &[pipeline as u64]);
    }

    #[inline]
    fn put(&mut self, op: u64, args: &[u64]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        self.words.push(op | (args.len() as u64) << 16);
        self.words.extend_from_slice(args);
        if self.words.len() >= chunk() {
            self.hand_over();
        }
    }

    /// Appends raw bytes padded to an 8-byte word boundary without zero-filling
    /// words that will be immediately overwritten.
    ///
    /// Caller must have reserved at least `blob.len().div_ceil(8)` words in
    /// `self.words`.
    #[inline]
    fn push_blob_reserved(&mut self, blob: &[u8]) {
        let words = blob.len().div_ceil(8);
        if words == 0 {
            return;
        }
        let from = self.words.len();
        debug_assert!(self.words.capacity() - from >= words);
        // SAFETY: caller reserved `words` u64s; when `blob.len()` is not a
        // multiple of 8 we zero the trailing word before copying `blob.len()`
        // bytes, so every byte in `from..from + words` is initialized before
        // advancing `len`.
        unsafe {
            let dst = self.words.as_mut_ptr().add(from);
            if blob.len() & 7 != 0 {
                dst.add(words - 1).write(0);
            }
            std::ptr::copy_nonoverlapping(blob.as_ptr(), dst.cast::<u8>(), blob.len());
            self.words.set_len(from + words);
        }
    }

    /// [`Self::put`] of some words and then the bytes of some things.
    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        let mut payload_words = args.len();
        for blob in blobs {
            payload_words += blob.len().div_ceil(8);
        }
        self.words.reserve(1 + payload_words);
        self.words.push(op | (payload_words as u64) << 16);
        self.words.extend_from_slice(args);
        for blob in blobs {
            self.push_blob_reserved(blob);
        }
        if self.words.len() >= chunk() {
            self.hand_over();
        }
    }

    fn hand_over(&mut self) {
        let Some(recording) = &self.recording else { return };
        if self.words.is_empty() {
            return;
        }
        let fresh = take_word_buf();
        let words = std::mem::replace(&mut self.words, fresh);
        recording.handed.fetch_add(1, Release);
        let schedule = {
            let mut inner = held(&recording.inner);
            inner.chunks.push_back(words);
            if !self.refs.is_empty() {
                inner.refs.append(&mut self.refs);
            }
            !std::mem::replace(&mut inner.scheduled, true)
        };
        if !schedule {
            // A thread (of ours, or the title's) is on it and takes this
            // chunk too, in order.
            return;
        }
        // Not deferring: translated here, at once, as without the deferral
        // ([`adapt`]). Not while this thread rewrites a global table: the
        // translation would wait for the rewrite it is inside.
        if !deferring() && !REWRITING.get() {
            recording.clone().run_guarded();
            return;
        }
        {
            let mut ready = held(&READY);
            recording.in_ready.store(true, Release);
            ready.push_back(recording.clone());
        }
        WORK.notify_one();
    }

    fn close(&mut self) {
        if self.closed {
            return;
        }
        self.put(CLOSE, &[]);
        self.closed = true;
        self.hand_over();
    }
}

/// Streams' memory to use again.
static WORDS: Mutex<Pool> = Mutex::new(Pool::new());

/// The most bytes of streams [`WORDS`] keeps: a stream is usually made with
/// `chunk() + 256` words (5 KiB), so 1,024 of them are 5 MiB. Without a
/// ceiling in bytes, 1,024 streams grown to `16 * CHUNK` words would be kept
/// for good (48 MiB).
const POOL_BYTES: usize = 8 << 20;

/// Streams kept to use again, at most 1,024 and [`POOL_BYTES`].
struct Pool {
    streams: Vec<Vec<u64>>,
    bytes: usize,
}

impl Pool {
    const fn new() -> Self {
        Pool { streams: Vec::new(), bytes: 0 }
    }

    fn take(&mut self) -> Option<Vec<u64>> {
        let s = self.streams.pop()?;
        self.bytes -= s.capacity() * 8;
        Some(s)
    }

    /// Keeps `s` if it fits; else it is freed.
    fn keep(&mut self, mut s: Vec<u64>) {
        let bytes = s.capacity() * 8;
        if self.streams.len() < 1024 && s.capacity() <= 16 * CHUNK && self.bytes + bytes <= POOL_BYTES {
            s.clear();
            self.bytes += bytes;
            self.streams.push(s);
        }
    }
}

/// Thread-local word-buffer cache so recording & translator threads recycle
/// 384-word chunks without hitting the global `WORDS` mutex on every hand-over.
const TLS_WORDS_MAX: usize = 8;
const TLS_WORDS_BATCH: usize = 4;

thread_local! {
    static TLS_WORDS: std::cell::RefCell<Vec<Vec<u64>>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn take_word_buf() -> Vec<u64> {
    if let Ok(Some(buf)) = TLS_WORDS.try_with(|c| c.borrow_mut().pop()) {
        return buf;
    }
    let mut pulled = [const { None }; TLS_WORDS_BATCH];
    let mut n = 0;
    {
        let mut pool = held(&WORDS);
        while n < TLS_WORDS_BATCH {
            if let Some(s) = pool.take() {
                pulled[n] = Some(s);
                n += 1;
            } else {
                break;
            }
        }
    }
    if n == 0 {
        return Vec::with_capacity(chunk() + 256);
    }
    let first = pulled[0].take().unwrap();
    if n > 1 {
        let _ = TLS_WORDS.try_with(|c| {
            let mut local = c.borrow_mut();
            for slot in &mut pulled[1..n] {
                if let Some(s) = slot.take() {
                    local.push(s);
                }
            }
        });
    }
    first
}

fn give_back(streams: Vec<Vec<u64>>) {
    if streams.is_empty() {
        return;
    }
    let mut spill = Vec::new();
    let kept_local = TLS_WORDS.try_with(|c| {
        let mut local = c.borrow_mut();
        for mut s in streams {
            if s.capacity() <= 16 * CHUNK && local.len() < TLS_WORDS_MAX {
                s.clear();
                local.push(s);
            } else {
                spill.push(s);
            }
        }
    });
    if kept_local.is_err() || !spill.is_empty() {
        let mut words = held(&WORDS);
        for s in spill {
            words.keep(s);
        }
    }
}

/// Recordings with words to translate, waiting for a thread.
static READY: Mutex<VecDeque<Arc<Recording>>> = Mutex::new(VecDeque::new());
static WORK: Condvar = Condvar::new();


/// Lists of ours no recording uses.
static BACKS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// A title list's calls, handed over in chunks, and the list of ours they
/// are made on.
pub(crate) struct Recording {
    kind: u32,
    inner: Mutex<Inner>,
    /// Translated to its end.
    done: AtomicBool,
    /// Currently queued in [`READY`]; updated under the `READY` lock so
    /// [`Self::claim`] and [`submitted`] skip locking `READY` when not queued.
    in_ready: AtomicBool,
    /// Threads waiting for an intermediate chunk (`wait(false)`).
    waiters_chunk: std::sync::atomic::AtomicU32,
    /// Threads waiting for completion (`wait(true)` / `submitted()`).
    waiters_done: std::sync::atomic::AtomicU32,
    /// Mirror of `inner.back` for lock-free reads once created.
    back_ptr: std::sync::atomic::AtomicUsize,
    /// Told when chunks are translated and when it is done.
    moved: Condvar,
    abandoned: AtomicBool,
    /// Chunks handed over, and translated.
    handed: AtomicU64,
    translated: AtomicU64,
}

#[derive(Default)]
struct Inner {
    chunks: VecDeque<Vec<u64>>,
    /// Streams translated (commands may name places in them until the end).
    kept: Vec<Vec<u64>>,
    /// COM objects (`This`) pinned via `AddRef` for the duration of this
    /// recording; released after `CLOSE` finishes translating or on `Drop`.
    refs: Vec<usize>,
    /// It is among [`READY`] or being translated.
    scheduled: bool,
    /// The list of ours (0: none yet).
    back: usize,
    /// That list was closed by the stream.
    closed: bool,
}

impl Recording {
    fn new(kind: u32) -> Self {
        Recording {
            kind,
            inner: Mutex::default(),
            done: AtomicBool::new(false),
            in_ready: AtomicBool::new(false),
            waiters_chunk: std::sync::atomic::AtomicU32::new(0),
            waiters_done: std::sync::atomic::AtomicU32::new(0),
            back_ptr: std::sync::atomic::AtomicUsize::new(0),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
            handed: AtomicU64::new(0),
            translated: AtomicU64::new(0),
        }
    }

    fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    /// The list of ours it went to (null: none yet).
    fn back(&self) -> This {
        let p = self.back_ptr.load(Acquire);
        if p != 0 {
            return p as This;
        }
        held(&self.inner).back as This
    }

    /// Takes it out of [`READY`] if no thread has taken it yet: the caller
    /// translates it ([`Self::run`]).
    fn claim(self: &Arc<Self>) -> bool {
        if !self.in_ready.load(Acquire) {
            return false;
        }
        let mut ready = held(&READY);
        match ready.iter().position(|r| Arc::ptr_eq(r, self)) {
            Some(i) => {
                ready.remove(i);
                self.in_ready.store(false, Release);
                true
            }
            None => false,
        }
    }

    /// Waits until the chunks handed over so far are translated (and with
    /// `whole`, until it is done); translates it here if no thread of ours
    /// has taken it.
    fn wait(self: &Arc<Self>, whole: bool) {
        let target = self.handed.load(Acquire);
        let waiter = if whole { &self.waiters_done } else { &self.waiters_chunk };
        loop {
            let finished = if whole { self.done() } else { self.translated.load(Acquire) >= target };
            if finished {
                return;
            }
            if self.claim() {
                self.run_guarded();
                continue;
            }
            let inner = held(&self.inner);
            let finished = if whole { self.done() } else { self.translated.load(Acquire) >= target };
            if finished {
                return;
            }
            waiter.fetch_add(1, AcqRel);
            // (Timed: a chunk handed after the check is told too, but a
            // claim of ours races the thread that takes it.)
            let res = self.moved.wait_timeout(inner, std::time::Duration::from_millis(2));
            waiter.fetch_sub(1, Release);
            drop(res);
        }
    }

    fn run_guarded(self: &Arc<Self>) {
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run())).is_err() {
            crate::host::fail(format_args!("a thread that translates lists panicked"));
        }
    }

    /// Translates what there is. Combines recording the previous chunk's
    /// completion with popping the next chunk under a single `self.inner` lock.
    fn run(self: &Arc<Self>) {
        let mut prev: Option<(Vec<u64>, bool)> = None;
        let mut back: This = std::ptr::null();
        loop {
            let (chunk, wake_done) = {
                let mut inner = held(&self.inner);
                if let Some((done_chunk, closed)) = prev.take() {
                    inner.kept.push(done_chunk);
                    self.translated.fetch_add(1, Release);
                    if closed {
                        let wake =
                            self.waiters_chunk.load(Acquire) != 0 || self.waiters_done.load(Acquire) != 0;
                        inner.closed = true;
                        let kept = std::mem::take(&mut inner.kept);
                        let next_chunk = inner.chunks.pop_front();
                        let refs = if next_chunk.is_none() {
                            inner.scheduled = false;
                            std::mem::take(&mut inner.refs)
                        } else {
                            Vec::new()
                        };
                        self.done.store(true, Release);
                        drop(inner);
                        give_back(kept);
                        if !refs.is_empty() {
                            release_refs(refs);
                        }
                        if wake {
                            self.moved.notify_all();
                        }
                        let Some(next_chunk) = next_chunk else {
                            return;
                        };
                        (next_chunk, false)
                    } else {
                        // Only intermediate-chunk waiters need waking before `CLOSE`.
                        let wake = self.waiters_chunk.load(Acquire) != 0;
                        let next_chunk = inner.chunks.pop_front();
                        if next_chunk.is_none() {
                            inner.scheduled = false;
                            drop(inner);
                            if wake {
                                self.moved.notify_all();
                            }
                            return;
                        }
                        (next_chunk.unwrap(), wake)
                    }
                } else {
                    let Some(chunk) = inner.chunks.pop_front() else {
                        inner.scheduled = false;
                        let wake =
                            self.waiters_chunk.load(Acquire) != 0 || self.waiters_done.load(Acquire) != 0;
                        drop(inner);
                        if wake {
                            self.moved.notify_all();
                        }
                        return;
                    };
                    if inner.back == 0 {
                        let b = back_list(self.kind) as usize;
                        inner.back = b;
                        self.back_ptr.store(b, Release);
                    }
                    back = inner.back as This;
                    (chunk, false)
                }
            };
            if wake_done {
                self.moved.notify_all();
            }
            // (A global table is read under [`reading`], at each draw.)
            let (_calls, closed) = translate(back, &chunk, &self.abandoned);
            prev = Some((chunk, closed));
        }
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        give_back(inner.chunks.drain(..).chain(std::mem::take(&mut inner.kept)).collect());
        if inner.back != 0 {
            if !inner.closed {
                // Left in the middle.
                super::close(inner.back as This);
            }
            const BACKS_MOST: usize = 256;
            let keep = {
                let mut backs = held(&BACKS);
                (backs.len() < BACKS_MOST).then(|| backs.push(inner.back)).is_some()
            };
            if !keep {
                // SAFETY: `back_list` made it with `Box::into_raw`; nobody uses it.
                unsafe { drop(Box::from_raw(inner.back as *mut List)) };
            }
        }
        let refs = std::mem::take(&mut inner.refs);
        if !refs.is_empty() {
            release_refs(refs);
        }
    }
}

/// A list of ours, closed (opened by its stream's first call, a reset).
fn back_list(kind: u32) -> This {
    if let Some(back) = held(&BACKS).pop() {
        // SAFETY: a list of ours nobody uses.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    Box::into_raw(super::back_list_boxed(kind)).cast_const().cast()
}

thread_local! {
    /// This thread is one of ours that translates.
    static TRANSLATOR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn threads() -> usize {
    if let Ok(raw) = std::env::var("LARP_THIN_THREADS")
        && let Ok(n) = raw.trim().parse::<usize>()
        && n >= 1
    {
        return n.min(MOST_THREADS);
    }
    let cpus = std::thread::available_parallelism().map_or(8, |n| n.get());
    // Empirical 6C/12T A/B benchmark (Ryzen 6C/12T city pure-CPU): 6 translators
    // hit 43.00 median FPS (23.30 ms, cpu_med 6.00 ms) vs 40.80 FPS with 10
    // (+2.20 FPS / +5.4%) because 10 translators oversubscribe 6 physical cores
    // alongside the Xbox title threads. Half logical cores (6 on 12T, 8 on 16T+)
    // keeps both title and translator threads off each other's cores.
    (cpus / 2).clamp(2, 8)
}

fn start() {
    let n = threads();
    for i in 0..n {
        let worker = move || {
            TRANSLATOR.set(true);
            SHARD.set(i.min(MOST_THREADS - 1));
            loop {
                let recording = {
                    let mut ready = held(&READY);
                    loop {
                        if let Some(r) = ready.pop_front() {
                            r.in_ready.store(false, Release);
                            break r;
                        }
                        ready = WORK.wait(ready).unwrap_or_else(|e| e.into_inner());
                    }
                };
                recording.run_guarded();
            }
        };
        if let Err(e) = std::thread::Builder::new().name(format!("larp-list-{i}")).spawn(worker) {
            tracing::warn!(error = %e, "deferred lists: a thread less to translate them");
        }
    }
    tracing::info!(threads = n, "deferred lists: list calls are written down and translated by threads of ours (LARP_DEFER_LISTS=1, or auto: as tried)");
}

/// The front of a title list whose calls are written down.
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time.
    unsafe { &mut (*this.cast_mut().cast::<List>()).thin }
}

/// Whether `this` is a title list whose calls are written down.
pub(crate) fn is_front(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: an object whose first field is its function table.
    let table = unsafe { this.cast::<*const ()>().read() };
    table == super::THIN_FUNCTIONS.0.as_ptr().cast() || table == super::NEWER_THIN_FUNCTIONS.0.as_ptr().cast()
}

/// The list of ours to use for `this` now, for a call made outside the
/// stream (a method not written down, an upscaler's or a ray tracing
/// build's recording): what was handed over before is translated first, so
/// the call takes its place in order. `this` itself if it is not a title
/// list written down; null if it has no recording.
pub(crate) fn for_external(this: This) -> This {
    if !is_front(this) {
        return this;
    }
    let front = front(this);
    front.hand_over();
    let Some(recording) = front.recording.clone() else {
        return std::ptr::null();
    };
    recording.wait(false);
    recording.back()
}

/// The list a submission of `this` will name in its place ([`submitted`]):
/// the list of ours of its recording so far (no wait), else `this`.
pub(crate) fn submitted_as(this: This) -> This {
    if !is_front(this) {
        return this;
    }
    match &front(this).recording {
        Some(recording) => recording.back(),
        None => this,
    }
}

/// The lists of ours for the title lists of a submission, in order, each
/// translated to its end (lists not written down as they are).
///
/// Batch-aware submission drain (VODKA Wave 8): closes and marks every front
/// list in the batch upfront, promotes still-queued recordings of this
/// blocking submission to the front of [`READY`] ahead of next-frame lists,
/// and lets the submitting thread steal & translate any queued recording in
/// the batch before ever sleeping on a condvar.
pub(crate) fn submitted(lists: &[This]) -> Vec<This> {
    let mut out = Vec::with_capacity(lists.len());
    let mut pending: Vec<(usize, Arc<Recording>)> = Vec::new();
    for &l in lists {
        if !is_front(l) {
            out.push(l);
            continue;
        }
        let front = front(l);
        front.close();
        front.submitted = true;
        if let Some(recording) = &front.recording {
            if recording.done() {
                let back = recording.back();
                if !back.is_null() {
                    out.push(back);
                }
            } else {
                let idx = out.len();
                out.push(std::ptr::null());
                pending.push((idx, Arc::clone(recording)));
            }
        }
    }
    if !pending.is_empty() {
        // Promote every queued recording in this blocking submission to the
        // front of `READY` (preserving batch order) and immediately claim one
        // for this thread if available.
        let mut first_claimed: Option<Arc<Recording>> = None;
        if pending.iter().any(|(_, r)| r.in_ready.load(Acquire)) {
            let mut ready = held(&READY);
            if !ready.is_empty() {
                let mut promoted: Vec<Arc<Recording>> = Vec::new();
                for (_, rec) in &pending {
                    if !rec.done()
                        && rec.in_ready.load(Acquire)
                        && let Some(pos) = ready.iter().position(|r| Arc::ptr_eq(r, rec))
                        && let Some(r) = ready.remove(pos)
                    {
                        promoted.push(r);
                    }
                }
                let mut iter = promoted.into_iter();
                if let Some(first) = iter.next() {
                    first.in_ready.store(false, Release);
                    first_claimed = Some(first);
                    for r in iter.rev() {
                        ready.push_front(r);
                    }
                }
            }
        }
        if let Some(rec) = first_claimed {
            rec.run_guarded();
        }
        // Drain all remaining incomplete recordings: prefer stealing any
        // queued item in this batch over sleeping on an in-flight item.
        let dropped_sentinel: This = std::ptr::NonNull::<Object>::dangling().as_ptr();
        let mut any_dropped = false;
        loop {
            pending.retain(|(idx, r)| {
                if r.done() {
                    let back = r.back();
                    if back.is_null() {
                        out[*idx] = dropped_sentinel;
                        any_dropped = true;
                    } else {
                        out[*idx] = back;
                    }
                    false
                } else {
                    true
                }
            });
            if pending.is_empty() {
                break;
            }
            let claimed = if pending.iter().any(|(_, r)| r.in_ready.load(Acquire)) {
                let mut ready = held(&READY);
                let mut found = None;
                for (_, rec) in &pending {
                    if rec.in_ready.load(Acquire)
                        && let Some(pos) = ready.iter().position(|r| Arc::ptr_eq(r, rec))
                        && let Some(r) = ready.remove(pos)
                    {
                        r.in_ready.store(false, Release);
                        found = Some(r);
                        break;
                    }
                }
                found
            } else {
                None
            };
            if let Some(rec) = claimed {
                rec.run_guarded();
                continue;
            }
            // All remaining recordings are actively running on `larp-list-*`
            // threads; wait briefly on the first one.
            let (_, target) = &pending[0];
            let inner = held(&target.inner);
            if !target.done() {
                target.waiters_done.fetch_add(1, AcqRel);
                let res = target.moved.wait_timeout(inner, std::time::Duration::from_millis(1));
                target.waiters_done.fetch_sub(1, Release);
                drop(res);
            }
        }
        if any_dropped {
            out.retain(|&p| p != dropped_sentinel);
        }
    }
    out
}

/// Before the title rewrites a global block's table (once a frame): while the
/// returned guard lives, each persistent table this thread writes is kept from
/// the draws being translated, from its first write on ([`table_writing`]).
/// The caller lets one rewrite run at a time (the front end's lock): a rewrite
/// takes tables' locks in the order it writes them. (Waiting first for
/// everything handed over to be translated cost the title's threads ~119 ms a
/// frame at a heavy spot.)
pub(crate) fn drain() -> Option<Rewriting> {
    on().then(Rewriting::begin)
}

/// The title's persistent tables: 62 global blocks, two frame halves each. A
/// set of them is a `u128`; more tables would share locks.
const TABLES: usize = 128;

/// Per persistent table, a lock per translating thread (and one for the
/// others), each on its own cache line: a draw being translated reads a table
/// under its thread's ([`reading`]); a rewrite takes them all. With one lock
/// for all tables every draw stayed out of any rewrite: in a trace of a heavy
/// spot, seven or eight of eight translating threads stood at it a quarter of
/// the time a submission waited for them. A draw holds one table's lock at a
/// time and waits for no other, so a rewrite may take them in any order.
#[repr(align(64))]
struct Shard(std::sync::RwLock<()>);
const SHARDS: usize = MOST_THREADS + 1;
static LOCKS: [[Shard; SHARDS]; TABLES] = [const { [const { Shard(std::sync::RwLock::new(())) }; SHARDS] }; TABLES];

/// The locks a table has in use: one for each translating thread and one for
/// the others.
fn lanes() -> usize {
    static LANES: OnceLock<usize> = OnceLock::new();
    *LANES.get_or_init(|| threads().min(MOST_THREADS) + 1)
}

thread_local! {
    /// This thread's lock of each table.
    static SHARD: std::cell::Cell<usize> = const { std::cell::Cell::new(MOST_THREADS) };
    /// A rewrite is under way on this thread (what it hands over then goes to
    /// threads of ours, whatever [`adapt`] says), the tables it has locked,
    /// and their locks.
    static REWRITING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static LOCKED: std::cell::Cell<u128> = const { std::cell::Cell::new(0) };
    static HELD: std::cell::RefCell<Vec<std::sync::RwLockWriteGuard<'static, ()>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// A rewrite of a global table under way on this thread (not `Send`: the locks
/// it takes are the thread's).
pub(crate) struct Rewriting(std::marker::PhantomData<*const ()>);

impl Rewriting {
    fn begin() -> Self {
        REWRITING.set(true);
        Rewriting(std::marker::PhantomData)
    }
}

impl Drop for Rewriting {
    fn drop(&mut self) {
        REWRITING.set(false);
        LOCKED.set(0);
        HELD.with_borrow_mut(Vec::clear);
    }
}

/// Whether this thread is rewriting a global table.
pub(crate) fn rewriting() -> bool {
    REWRITING.get()
}

/// Persistent table `i` is about to be written on this thread: in a rewrite,
/// no draw reads it until the rewrite ends.
pub(crate) fn table_writing(i: u32) {
    if i as usize >= TABLES {
        // Tables past the locks' count share them (more waiting, no lock missed): said once.
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::info!(table = i, locks = TABLES, "deferred lists: a table past the lock count; it shares a lock"));
    }
    let table = i as usize % TABLES;
    if !REWRITING.get() || LOCKED.get() >> table & 1 != 0 {
        return;
    }
    HELD.with_borrow_mut(|held| {
        held.extend(LOCKS[table][..lanes()].iter().map(|s| s.0.write().unwrap_or_else(|e| e.into_inner())));
    });
    LOCKED.set(LOCKED.get() | 1 << table);
}

/// Around a draw's reading of persistent table `i` (`crate::draw`), with
/// calls written down: not while it is rewritten.
pub(crate) fn reading(i: u32) -> Option<std::sync::RwLockReadGuard<'static, ()>> {
    if !on() {
        return None;
    }
    let lane = SHARD.get().min(lanes() - 1);
    Some(LOCKS[i as usize % TABLES][lane].0.read().unwrap_or_else(|e| e.into_inner()))
}

// ---------------------------------------------------------------------------
// The words of a call.

/// An argument as a word.
trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
    /// Retain any COM object pointer carried by this argument.
    #[inline]
    fn retain(self, _front: &mut Front) {}
}
macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64);
impl Word for This {
    #[inline]
    fn word(self) -> u64 {
        self as u64
    }
    #[inline]
    fn unword(w: u64) -> Self {
        w as This
    }
    #[inline]
    fn retain(self, front: &mut Front) {
        front.retain(self);
    }
}
impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

/// The methods whose arguments are all plain values: the one the title
/// calls, and the call made of it later.
macro_rules! plain {
    ($($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[repr(u64)]
        enum Plain { $($op),* , END }
        $(extern "system" fn $name(this: This $(, $a: $t)*) {
            let f = front(this);
            $(Word::retain($a, f);)*
            f.put(Plain::$op as u64, &[$(Word::word($a)),*]);
        })*
        /// Whether `op` was one of them; made on `list`.
        #[inline]
        fn run_plain(op: u64, list: This, w: &[u64]) -> bool {
            match op {
                $(n if n == Plain::$op as u64 => {
                    let mut words = w.iter();
                    $(let $a: $t = Word::unword(words.next().copied().unwrap_or(0));)*
                    let _ = words;
                    let _ = $was(list $(, $a)*);
                })*
                _ => return false,
            }
            true
        }
    };
}

plain! {
    TOPOLOGY topology = state::topology, (v: u32);
    STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
    DEPTH_BOUNDS depth_bounds = state::depth_bounds, (min: f32, max: f32);
    QUAD_MASK quad_mask = state::quad_mask, (mask: u64);
    COMPUTE_CONSTANT compute_constant = state::compute_constant, (slot: u32, value: u32, offset: u32);
    GRAPHICS_CONSTANT graphics_constant = state::graphics_constant, (slot: u32, value: u32, offset: u32);
    COMPUTE_VIEW compute_view = state::compute_view, (slot: u32, address: u64);
    GRAPHICS_VIEW graphics_view = state::graphics_view, (slot: u32, address: u64);
    SET_PIPELINE set_pipeline = super::set_pipeline, (pipeline: This);
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    BEGIN_QUERY begin_query = super::begin_query, (heap: This, kind: u32, index: u32);
    END_QUERY end_query = super::end_query, (heap: This, kind: u32, index: u32);
    RESOLVE_QUERIES resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT_VALUE wait_value = super::wait_value, (address: u64, comparison: u32, reference: u32, mask: u32, flags: u32);
    WAIT_VALUE64 wait_value64 = super::wait_value64, (address: u64, comparison: u32, reference: u64, flags: u32);
    SYNC_CACHE sync_cache = super::sync_cache, (flags: u32, control: u32, address: u64, size: u64);
    SYNC_WAIT sync_wait = super::sync_wait, (flags: u32, control: u32, address: u64, size: u64);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const RESET: u64 = after(0);
const CLOSE: u64 = after(1);
const UPLOAD: u64 = after(2);
const BARRIER: u64 = after(3);
const BARRIER_GROUPS: u64 = after(4);
const VIEWPORTS: u64 = after(5);
const SCISSORS: u64 = after(6);
const BLEND_FACTOR: u64 = after(7);
const HEAPS: u64 = after(8);
const COMPUTE_CONSTANTS: u64 = after(9);
const GRAPHICS_CONSTANTS: u64 = after(10);
const INDEX_BUFFER: u64 = after(11);
const VERTEX_BUFFERS: u64 = after(12);
const TARGETS: u64 = after(13);
const CLEAR_RTV: u64 = after(14);
const CLEAR_DSV: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);
const TABLE: u64 = after(17);
const ROOT_VIEW: u64 = after(18);
// after(19) .. after(21): UAV clears and discards, recorded where the list has them (not in this line:
// its list table leaves those methods unimplemented, so they are not written down).

/// The bytes of `count` things at `items` (none if null).
fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

/// Where the things are in a stream (null for none).
fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() { std::ptr::null() } else { w[from..].as_ptr().cast() }
}

/// [`at`] where an empty array is not null.
fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: at most one past the end.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

/// A render target or depth view's record: as large as `RtvRecord` (the
/// title's view slots are 128 bytes apart).
const RECORD: usize = size_of::<crate::descriptor::RtvRecord>().div_ceil(8);
fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: a view slot the title passes (larger than a record).
        unsafe {
            std::ptr::copy_nonoverlapping(
                handle as *const u8,
                words.as_mut_ptr().cast(),
                size_of::<crate::descriptor::RtvRecord>(),
            )
        };
    }
    words
}

// ---------------------------------------------------------------------------
// The methods that write their calls down.

extern "system" fn list_close(this: This) -> HRESULT {
    front(this).close();
    S_OK
}
extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    front(this).begin(kind, pipeline);
    S_OK
}
extern "system" fn list_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    list_reset(this, allocator, pipeline)
}

/// A block handed out by [`allocate_upload`]: ours until the list of ours
/// takes it (its stream's `UPLOAD`).
struct Upload(Vec<u8>, u64, u64);

/// As [`super::allocate_upload`]: the block is made now (the title writes
/// it at once); the list of ours keeps it and its state is told its range
/// in order.
extern "system" fn allocate_upload(this: This, size: u32, alignment: u32) -> *mut u8 {
    let (size, align) = (u64::from(size), (alignment as usize).max(16));
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let f = front(this);
    let mut block = vec![0u8; len];
    let start = block.as_mut_ptr();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let place = unsafe { start.add(start.align_offset(align)) };
    if f.closed || f.recording.is_none() {
        // Not null: without the deferral a block is handed out whatever the
        // list's state, and the title reads through what it is given.
        f.unrecorded.push(block);
        return place;
    }
    // (Moving the vector keeps its heap block where it is.)
    let upload = Box::new(Upload(block, place as u64, size));
    f.put(UPLOAD, &[Box::into_raw(upload) as u64]);
    place
}

extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() {
        let f = front(this);
        // SAFETY: the title passes `count` barriers.
        let slice = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        for b in slice {
            f.retain(b.first);
            if b.kind == 1 {
                f.retain(b.second as This);
            }
        }
        f.put_with(BARRIER, &[u64::from(count)], &[bytes_of(barriers, count as usize)]);
    }
    0
}

/// `D3D12_BARRIER_GROUP` as the title builds it (`crate::barriers`): its
/// records' size by kind (global, texture, buffer).
#[repr(C)]
#[derive(Clone, Copy)]
struct Group {
    kind: u32,
    count: u32,
    records: *const u8,
}
const _: () = assert!(size_of::<Group>() == 16);
fn group_record_size(kind: u32) -> Option<usize> {
    match kind {
        0 => Some(16),
        1 => Some(64),
        2 => Some(40),
        _ => None,
    }
}
/// The most groups and records a call has (as `crate::barriers` reads them).
const MOST_GROUPS: u32 = 256;
const MOST_RECORDS: u32 = 1024;

/// The groups and their records copied: `(count, carried)`, then per group
/// its kind and count, then the records. Not carried (a group of a kind
/// unknown, too many): null groups, which `crate::barriers` takes as a full
/// barrier.
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    let f = front(this);
    if f.closed || f.recording.is_none() {
        return;
    }
    let mut payload_words = 2usize;
    let carried = !groups.is_null() && count > 0 && count <= MOST_GROUPS && {
        // SAFETY: the title passes `count` groups.
        let gs = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        let mut ok = true;
        payload_words += gs.len();
        for g in gs {
            let Some(size) = group_record_size(g.kind) else {
                ok = false;
                break;
            };
            if g.count != 0 && (g.records.is_null() || g.count > MOST_RECORDS) {
                ok = false;
                break;
            }
            payload_words += (size * g.count as usize).div_ceil(8);
        }
        ok
    };
    if !carried {
        f.put(BARRIER_GROUPS, &[u64::from(count), 0]);
        return;
    }
    // SAFETY: as above.
    let gs = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    // Write header, `[count, 1]`, group heads, and record blobs straight into
    // `f.words` with zero intermediate `Vec` allocations.
    f.words.reserve(1 + payload_words);
    f.words.push(BARRIER_GROUPS | (payload_words as u64) << 16);
    f.words.push(u64::from(count));
    f.words.push(1);
    for g in gs {
        f.words.push(u64::from(g.kind) | u64::from(g.count) << 32);
    }
    for g in gs {
        let size = group_record_size(g.kind).unwrap_or(0);
        let bytes = bytes_of(g.records, size * g.count as usize);
        // Retain every `ID3D12Resource*` referenced by texture (offset 24, stride 64)
        // or buffer (offset 16, stride 40) barrier records.
        let res_off = match g.kind {
            1 => Some(24usize),
            2 => Some(16usize),
            _ => None,
        };
        if let Some(off) = res_off
            && size >= off + size_of::<usize>()
        {
            for rec in bytes.chunks_exact(size) {
                let raw = usize::from_ne_bytes(rec[off..off + size_of::<usize>()].try_into().unwrap());
                f.retain(raw as This);
            }
        }
        f.push_blob_reserved(bytes);
    }
    if f.words.len() >= chunk() {
        f.hand_over();
    }
}

extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(BLEND_FACTOR, &[u64::from(given)], &[bytes_of(factor, usize::from(given))]);
}
extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    let f = front(this);
    if count > 0 {
        // SAFETY: the title passes `count` descriptor heap pointers.
        for &heap in unsafe { std::slice::from_raw_parts(items, count as usize) } {
            f.retain(heap);
        }
    }
    f.put_with(HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
fn constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        op,
        &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}
extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, COMPUTE_CONSTANTS, slot, count, values, offset);
}
extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, GRAPHICS_CONSTANTS, slot, count, values, offset);
}

/// A table bound: with the layout of the fill this thread made just before
/// (`crate::tablefill::noted`, taken now: it is this thread's).
fn bind_table(this: This, compute: bool, slot: u32, handle: u64) {
    let noted = crate::tablefill::noted(handle);
    front(this).put(
        TABLE,
        &[u64::from(compute) | u64::from(noted.is_some()) << 1 | u64::from(slot) << 32, handle, noted.unwrap_or(0)],
    );
}
extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
    bind_table(this, true, slot, handle);
}
extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
    bind_table(this, false, slot, handle);
}

/// A root shader resource or unordered access view: with the size the
/// engine's setter stored on this thread (`crate::rootsize`, taken now).
fn root_view(this: This, compute: bool, uav: bool, slot: u32, address: u64) {
    let size = state::root_size(compute, uav, slot, address);
    front(this).put(ROOT_VIEW, &[u64::from(compute) | u64::from(slot) << 32, address, size]);
}
extern "system" fn compute_srv(this: This, slot: u32, address: u64) {
    root_view(this, true, false, slot, address);
}
extern "system" fn graphics_srv(this: This, slot: u32, address: u64) {
    root_view(this, false, false, slot, address);
}
extern "system" fn compute_uav(this: This, slot: u32, address: u64) {
    root_view(this, true, true, slot, address);
}
extern "system" fn graphics_uav(this: This, slot: u32, address: u64) {
    root_view(this, false, true, slot, address);
}

extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    front(this).put_with(INDEX_BUFFER, &[u64::from(given)], &[bytes_of(view, usize::from(given))]);
}
extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    front(this).put_with(
        VERTEX_BUFFERS,
        &[u64::from(start) | u64::from(count) << 32, u64::from(given)],
        &[bytes_of(views, if given { count as usize } else { 0 })],
    );
}
extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut records = [0u64; RECORD * 9];
    let mut present = 0u64;
    for i in 0..count {
        // SAFETY: the title passes `count` handles, or the first of a range
        // of views 128 bytes apart.
        let handle = unsafe { if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) } };
        present |= u64::from(handle != 0) << i;
        records[i * RECORD..(i + 1) * RECORD].copy_from_slice(&record(handle));
    }
    records[count * RECORD..(count + 1) * RECORD].copy_from_slice(&record(depth));
    let records = &records[..(count + 1) * RECORD];
    front(this).put_with(
        TARGETS,
        &[count as u64, present, u64::from(depth != 0)],
        &[bytes_of(records.as_ptr(), records.len())],
    );
}
extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(color, 1), bytes_of(rects, count as usize)],
    );
}
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_DSV,
        &[u64::from(count), u64::from(flags) | u64::from(stencil) << 32, Word::word(depth)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(rects, count as usize)],
    );
}
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let f = front(this);
    // SAFETY: checked non-null; the title passes copy locations.
    unsafe {
        f.retain((*dst).resource);
        f.retain((*src).resource);
    }
    let boxed = !source_box.is_null();
    f.put_with(
        COPY_TEXTURE,
        &[u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
        &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
    );
}
#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

// ---------------------------------------------------------------------------
// The calls made of the words.

#[inline]
fn w_at(w: &[u64], i: usize) -> u64 {
    w.get(i).copied().unwrap_or(0)
}

/// Runs `f` with the host list and hoisted `MutexGuard` of an internal back
/// `List` (`list` is never a thin front list). Callers MUST drop `guard`
/// before invoking any `super::*` function that may mutate `List` fields
/// (`host`, `earlier`, `gate`) or re-lock `state`.
#[inline]
unsafe fn with_hoisted<'a>(
    list: This,
    guard: &mut Option<MutexGuard<'a, crate::draw::State>>,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State),
) {
    // SAFETY: `list` is an internal back `List` owned exclusively by this
    // translator while `translate` runs; `host` and `state` are disjoint fields.
    let ptr = list.cast::<List>();
    let Some(host) = (unsafe { (*ptr).host.as_ref() }) else {
        return;
    };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let state = guard.get_or_insert_with(|| held(unsafe { &(*ptr).state }));
    f(host, state);
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// Makes the calls of a stream on `list`: how many, and whether the last
/// one closed it. A recording let go of passes its calls over (all but
/// its reset and close, and the upload blocks it took).
fn translate(list: This, stream: &[u64], abandoned: &AtomicBool) -> (u64, bool) {
    let (mut i, mut calls, mut closed) = (0, 0, false);
    let (mut draws, mut dispatches) = (0u64, 0u64);
    let mut skip = abandoned.load(Acquire);
    // Hoist the `back.state` lock across consecutive draw-state commands in
    // this chunk instead of re-checking `is_front` and locking/unlocking the
    // mutex on every single command. Dropped before any non-state `super::*`
    // call so `List` fields (`host`, `earlier`, `gate`) and `state` never alias
    // or deadlock.
    let mut state_guard: Option<MutexGuard<'_, crate::draw::State>> = None;
    while i < stream.len() {
        let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        let w = &stream[i + 1..(i + 1 + len).min(stream.len())];
        i += 1 + len;
        calls += 1;
        if calls % 64 == 0 {
            skip = abandoned.load(Acquire);
        }
        if op == UPLOAD {
            // SAFETY: made by `allocate_upload`, named once.
            let Upload(block, place, size) = *unsafe { Box::from_raw(w[0] as *mut Upload) };
            // SAFETY: `list` is an internal back `List`; `uploads` is disjoint from `state`/`host`.
            unsafe { (*list.cast::<List>()).uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block) };
            if !skip {
                // SAFETY: `state_guard` is only borrowed from `list`'s `state` field.
                unsafe { with_hoisted(list, &mut state_guard, |_, s| s.upload_block(place, size)) };
            }
            continue;
        }
        if skip && op != CLOSE && op != RESET {
            continue;
        }
        // Hot draw-state opcodes: dispatch directly onto the hoisted
        // `(&HostList, &mut State)` without `for_external` / `is_front` or
        // per-command mutex lock/unlock.
        match op {
            n if n == Plain::TOPOLOGY as u64 => {
                let v = w_at(w, 0) as u32;
                unsafe { with_hoisted(list, &mut state_guard, |h, s| s.set_topology(h, v)) };
                continue;
            }
            n if n == Plain::STENCIL_REF as u64 => {
                let v = w_at(w, 0) as u32;
                unsafe { with_hoisted(list, &mut state_guard, |h, s| s.set_stencil_ref(h, v)) };
                continue;
            }
            n if n == Plain::DEPTH_BOUNDS as u64 => {
                let (min, max) = (f32::unword(w_at(w, 0)), f32::unword(w_at(w, 1)));
                unsafe { with_hoisted(list, &mut state_guard, |h, s| s.set_depth_bounds(h, min, max)) };
                continue;
            }
            n if n == Plain::QUAD_MASK as u64 => {
                let mask = w_at(w, 0);
                unsafe { with_hoisted(list, &mut state_guard, |_, s| s.set_quad_mask(mask)) };
                continue;
            }
            n if n == Plain::COMPUTE_CONSTANT as u64 => {
                let (slot, value, offset) = (w_at(w, 0) as u32, w_at(w, 1) as u32, w_at(w, 2) as u32);
                unsafe { with_hoisted(list, &mut state_guard, |_, s| s.set_constants(true, slot, &[value], offset)) };
                continue;
            }
            n if n == Plain::GRAPHICS_CONSTANT as u64 => {
                let (slot, value, offset) = (w_at(w, 0) as u32, w_at(w, 1) as u32, w_at(w, 2) as u32);
                unsafe { with_hoisted(list, &mut state_guard, |_, s| s.set_constants(false, slot, &[value], offset)) };
                continue;
            }
            n if n == Plain::COMPUTE_VIEW as u64 => {
                let _zone = larp_tracy::zone_fine!("list: root view");
                let (slot, address) = (w_at(w, 0) as u32, w_at(w, 1));
                #[cfg(feature = "diagnostics")]
                crate::writers::view(true, slot, address, false);
                unsafe { with_hoisted(list, &mut state_guard, |_, s| s.set_view(true, slot, address, 0)) };
                continue;
            }
            n if n == Plain::GRAPHICS_VIEW as u64 => {
                let _zone = larp_tracy::zone_fine!("list: root view");
                let (slot, address) = (w_at(w, 0) as u32, w_at(w, 1));
                #[cfg(feature = "diagnostics")]
                crate::writers::view(false, slot, address, false);
                unsafe { with_hoisted(list, &mut state_guard, |_, s| s.set_view(false, slot, address, 0)) };
                continue;
            }
            n if n == Plain::SET_PIPELINE as u64 => {
                let _zone = larp_tracy::zone_fine!("list: set pipeline");
                let pipeline = This::unword(w_at(w, 0));
                crate::pipeline::bound(pipeline);
                unsafe { with_hoisted(list, &mut state_guard, |_, s| s.set_pipeline(pipeline)) };
                continue;
            }
            n if n == Plain::DRAW as u64 => {
                let _zone = larp_tracy::zone_fine!("list: draw");
                draws += 1;
                crate::framewaits::happened(crate::framewaits::Then::Draw);
                let (v, inst, first, first_inst) =
                    (w_at(w, 0) as u32, w_at(w, 1) as u32, w_at(w, 2) as u32, w_at(w, 3) as u32);
                unsafe { with_hoisted(list, &mut state_guard, |h, s| s.draw(h, v, inst, first, first_inst)) };
                continue;
            }
            n if n == Plain::DRAW_INDEXED as u64 => {
                let _zone = larp_tracy::zone_fine!("list: draw");
                draws += 1;
                crate::framewaits::happened(crate::framewaits::Then::Draw);
                let (idx, inst, first, base, first_inst) = (
                    w_at(w, 0) as u32,
                    w_at(w, 1) as u32,
                    w_at(w, 2) as u32,
                    i32::unword(w_at(w, 3)),
                    w_at(w, 4) as u32,
                );
                unsafe {
                    with_hoisted(list, &mut state_guard, |h, s| {
                        s.draw_indexed(h, idx, inst, first, base, first_inst)
                    })
                };
                continue;
            }
            n if n == Plain::DISPATCH as u64 => {
                let _zone = larp_tracy::zone_fine!("list: dispatch");
                dispatches += 1;
                let (x, y, z) = (w_at(w, 0) as u32, w_at(w, 1) as u32, w_at(w, 2) as u32);
                unsafe { with_hoisted(list, &mut state_guard, |h, s| s.dispatch(h, x, y, z, false)) };
                continue;
            }
            n if n == Plain::DISPATCH_X as u64 => {
                let _zone = larp_tracy::zone_fine!("list: dispatch");
                let (x, y, z, flags) = (w_at(w, 0) as u32, w_at(w, 1) as u32, w_at(w, 2) as u32, w_at(w, 3) as u32);
                #[cfg(feature = "diagnostics")]
                super::count_dispatch_x(flags);
                dispatches += 1;
                let threads = flags & super::USE_THREAD_DIMENSIONS != 0;
                unsafe { with_hoisted(list, &mut state_guard, |h, s| s.dispatch(h, x, y, z, threads)) };
                continue;
            }
            n if n == Plain::DISPATCH_MESH as u64 => {
                let _zone = larp_tracy::zone_fine!("list: mesh dispatch");
                draws += 1;
                crate::framewaits::happened(crate::framewaits::Then::Draw);
                let (x, y, z) = (w_at(w, 0) as u32, w_at(w, 1) as u32, w_at(w, 2) as u32);
                if y * z != 1 {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(x, y, z, "mesh dispatches: one with y or z groups; only x is run (said once)")
                    });
                }
                unsafe { with_hoisted(list, &mut state_guard, |h, s| s.dispatch_mesh(h, x)) };
                continue;
            }
            n if n == Plain::DISPATCH_MESH_X as u64 => {
                let _zone = larp_tracy::zone_fine!("list: mesh dispatch");
                draws += 1;
                crate::framewaits::happened(crate::framewaits::Then::Draw);
                let (x, indirect) = (w_at(w, 0) as u32, w_at(w, 2));
                if indirect != 0 {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| tracing::warn!("mesh dispatches: an indirect one dropped (said once)"));
                    continue;
                }
                unsafe { with_hoisted(list, &mut state_guard, |h, s| s.dispatch_mesh(h, x)) };
                continue;
            }
            n if n == Plain::EXECUTE_INDIRECT as u64 => {
                let _zone = larp_tracy::zone_fine!("list: ExecuteIndirect");
                draws += 1;
                crate::framewaits::happened(crate::framewaits::Then::Draw);
                super::execute_indirect_with(
                    This::unword(w_at(w, 0)),
                    w_at(w, 1) as u32,
                    This::unword(w_at(w, 2)),
                    w_at(w, 3),
                    This::unword(w_at(w, 4)),
                    w_at(w, 5),
                    |spec, address, counter| {
                        const DISPATCH: u32 = 2;
                        let mut ran = false;
                        unsafe {
                            with_hoisted(list, &mut state_guard, |h, s| {
                                ran = s.execute_indirect(h, spec, address, counter);
                                if spec.0 != DISPATCH {
                                    s.queried(h, ran);
                                }
                            });
                        }
                        ran
                    },
                );
                continue;
            }
            TABLE => {
                let _zone = larp_tracy::zone_fine!("list: table");
                let (compute, noted, slot) = (w[0] & 1 != 0, w[0] & 2 != 0, (w[0] >> 32) as u32);
                let (handle, layout) = (w[1], noted.then_some(w[2]));
                unsafe { with_hoisted(list, &mut state_guard, |_, s| s.set_table_noted(compute, slot, handle, layout)) };
                continue;
            }
            ROOT_VIEW => {
                let _zone = larp_tracy::zone_fine!("list: root view");
                let (compute, slot) = (w[0] & 1 != 0, (w[0] >> 32) as u32);
                let (address, size) = (w[1], w[2]);
                unsafe { with_hoisted(list, &mut state_guard, |_, s| s.set_view(compute, slot, address, size)) };
                continue;
            }
            COMPUTE_CONSTANTS => {
                let _zone = larp_tracy::zone_fine!("list: constants");
                let (slot, offset, count) = (w[0] as u32, (w[0] >> 32) as u32, w[1] as u32);
                let values = state::items(at::<u32>(w, 2, count as usize), count);
                unsafe { with_hoisted(list, &mut state_guard, |_, s| s.set_constants(true, slot, values, offset)) };
                continue;
            }
            GRAPHICS_CONSTANTS => {
                let _zone = larp_tracy::zone_fine!("list: constants");
                let (slot, offset, count) = (w[0] as u32, (w[0] >> 32) as u32, w[1] as u32);
                let values = state::items(at::<u32>(w, 2, count as usize), count);
                unsafe { with_hoisted(list, &mut state_guard, |_, s| s.set_constants(false, slot, values, offset)) };
                continue;
            }
            VIEWPORTS => {
                let n = w.first().map_or(0, |&n| n as usize);
                let slice = state::items(at::<D3D12_VIEWPORT>(w, 1, n), n as u32);
                unsafe { with_hoisted(list, &mut state_guard, |h, s| s.set_viewports(h, slice)) };
                continue;
            }
            SCISSORS => {
                let n = w.first().map_or(0, |&n| n as usize);
                let slice = state::items(at::<RECT>(w, 1, n), n as u32);
                unsafe { with_hoisted(list, &mut state_guard, |h, s| s.set_scissors(h, slice)) };
                continue;
            }
            BLEND_FACTOR => {
                let n = w.first().map_or(0, |&n| n as usize);
                // SAFETY: `at` points to four floats in `w` or null.
                let factor = unsafe { at::<[f32; 4]>(w, 1, n).as_ref() };
                unsafe { with_hoisted(list, &mut state_guard, |h, s| s.set_blend_factor(h, factor)) };
                continue;
            }
            HEAPS => {
                let n = w.first().map_or(0, |&n| n as usize);
                let slice = state::items(at::<This>(w, 1, n), n as u32);
                unsafe { with_hoisted(list, &mut state_guard, |_, s| s.set_heaps(slice)) };
                continue;
            }
            INDEX_BUFFER => {
                let _zone = larp_tracy::zone_fine!("list: index buffer");
                let n = w.first().map_or(0, |&n| n as usize);
                // SAFETY: `at` points to an `IndexView` in `w` or null.
                let view = unsafe { at::<IndexView>(w, 1, n).as_ref() };
                unsafe { with_hoisted(list, &mut state_guard, |_, s| s.set_index_buffer(view)) };
                continue;
            }
            VERTEX_BUFFERS => {
                let _zone = larp_tracy::zone_fine!("list: vertex buffers");
                let (start, count) = (w[0] as u32, (w[0] >> 32) as u32);
                let views: *const VertexView = if w[1] != 0 { at_or(w, 2) } else { std::ptr::null() };
                unsafe {
                    with_hoisted(list, &mut state_guard, |_, s| {
                        if views.is_null() {
                            s.clear_vertex_buffers(start, count);
                        } else {
                            s.set_vertex_buffers(start, state::items(views, count));
                        }
                    })
                };
                continue;
            }
            TARGETS => {
                let _zone = larp_tracy::zone_fine!("list: targets");
                let n = w.first().map_or(0, |&n| (n as usize).min(8));
                let mut handles = [0u64; 8];
                let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
                for (k, h) in handles.iter_mut().enumerate().take(n) {
                    if w[1] >> k & 1 != 0 {
                        *h = place(k);
                    }
                }
                let depth = if w[2] != 0 { place(n) } else { 0 };
                unsafe { with_hoisted(list, &mut state_guard, |h, s| s.set_targets(h, &handles[..n], depth)) };
                continue;
            }
            _ => {}
        }
        // Release the hoisted `state` lock before any non-state `super::*`
        // command that may re-lock `state` or mutate `List` fields (`reset`,
        // `close`, `cut`, `end_at_write`, barriers, clears, copies, queries).
        state_guard = None;
        if run_plain(op, list, w) {
            continue;
        }
        let n = w.first().map_or(0, |&n| n as usize);
        match op {
            RESET => {
                // (Only whether there is an allocator is looked at.)
                let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
                super::reset(list, allocator, w[0] as This);
            }
            CLOSE => {
                super::close(list);
                closed = true;
            }
            BARRIER => {
                super::barrier(list, n as u32, at_or(w, 1));
            }
            BARRIER_GROUPS => {
                let carried = w.get(1) == Some(&1);
                if !carried {
                    super::barrier_groups(list, n as u32, std::ptr::null());
                    continue;
                }
                const STACK_GROUPS: usize = 16;
                let mut stack = [Group { kind: 0, count: 0, records: std::ptr::null() }; STACK_GROUPS];
                let mut heap: Vec<Group>;
                let groups: &mut [Group] = if n <= STACK_GROUPS {
                    &mut stack[..n]
                } else {
                    heap = vec![Group { kind: 0, count: 0, records: std::ptr::null() }; n];
                    &mut heap
                };
                let mut from = 2 + n;
                for (k, slot) in groups.iter_mut().enumerate() {
                    let head = w[2 + k];
                    let (kind, count) = (head as u32, (head >> 32) as u32);
                    let bytes = group_record_size(kind).unwrap_or(0) * count as usize;
                    *slot = Group { kind, count, records: at(w, from, bytes) };
                    from += bytes.div_ceil(8);
                }
                super::barrier_groups(list, n as u32, groups.as_ptr().cast());
            }
            CLEAR_RTV => {
                super::clear_rtv(list, w[1..].as_ptr() as u64, at_or(w, 1 + RECORD), n as u32, at(w, 1 + RECORD + 2, n));
            }
            CLEAR_DSV => {
                super::clear_dsv(
                    list,
                    w[3..].as_ptr() as u64,
                    w[1] as u32,
                    Word::unword(w[2]),
                    (w[1] >> 32) as u8,
                    n as u32,
                    at(w, 3 + RECORD, n),
                );
            }
            COPY_TEXTURE => {
                let step = size_of::<CopyLocation>().div_ceil(8);
                let boxed = (w[1] >> 32) as usize;
                super::copy_texture_region(
                    list,
                    at_or(w, 2),
                    w[0] as u32,
                    (w[0] >> 32) as u32,
                    w[1] as u32,
                    at_or(w, 2 + step),
                    at(w, 2 + 2 * step, boxed),
                );
            }
            _ => {}
        }
    }
    drop(state_guard);
    super::add_counts(draws, dispatches);
    (calls, closed)
}

/// The table of a list whose calls are written down: that of the others
/// with the methods that record replaced (slots as in [`super::METHODS`]).
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[142] = quad_mask as *const ();
        f[146] = barrier_groups as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

const MINE: [(usize, *const ()); 56] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (28, begin_query as *const ()),
    (29, end_query as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_srv as *const ()),
    (44, graphics_srv as *const ()),
    (45, compute_uav as *const ()),
    (46, graphics_uav as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (129, sync_cache as *const ()),
    (130, sync_wait as *const ()),
    (137, list_reset_x as *const ()),
    // (Kept as they are, written here so the table says so: they do not
    // touch the list.)
    (33, super::ignored_state as *const ()),
    (34, super::ignored_state as *const ()),
    (73, super::ignored_state as *const ()),
    (124, super::ignored_state as *const ()),
];

#[cfg(test)]
mod pool_tests {
    use super::*;

    #[test]
    fn the_pool_keeps_at_most_its_bytes() {
        let mut pool = Pool::new();
        // 1,024 streams grown to the most a stream may be kept at: 48 MiB
        // without the ceiling.
        for _ in 0..1024 {
            pool.keep(Vec::with_capacity(16 * CHUNK));
        }
        assert!(pool.bytes <= POOL_BYTES, "{} bytes kept", pool.bytes);
        assert_eq!(pool.bytes, pool.streams.iter().map(|s| s.capacity() * 8).sum::<usize>());
        // Bigger than a stream is kept at: freed.
        let before = pool.streams.len();
        let mut pool2 = Pool::new();
        pool2.keep(Vec::with_capacity(16 * CHUNK + 1));
        assert!(pool2.streams.is_empty() && pool2.bytes == 0);
        // Taking gives the bytes back, and room for another.
        let s = pool.take().expect("a stream kept");
        assert!(s.is_empty());
        assert_eq!(pool.streams.len(), before - 1);
        assert_eq!(pool.bytes, pool.streams.iter().map(|s| s.capacity() * 8).sum::<usize>());
        pool.keep(s);
        assert_eq!(pool.streams.len(), before);
        assert!(pool.bytes <= POOL_BYTES);
    }

    #[test]
    fn streams_of_the_usual_size_are_kept_as_before() {
        let mut pool = Pool::new();
        for _ in 0..2000 {
            pool.keep(Vec::with_capacity(chunk() + 256));
        }
        // The count, not the bytes, is what stops them (5 MiB < 8 MiB).
        assert_eq!(pool.streams.len(), 1024);
        assert!(pool.bytes <= POOL_BYTES);
        while pool.take().is_some() {}
        assert_eq!(pool.bytes, 0);
    }
}

#[cfg(test)]
mod table_tests {
    use super::*;

    /// Methods of the list table that a list written down may keep as they
    /// are: they do not touch the list's host side, or only for PIX (a
    /// front list has no host list, so its markers are logged only).
    fn kept_as_is() -> [*const (); 6] {
        [
            super::super::list_query as *const (),
            super::super::list_release as *const (),
            object::parent_device as *const (),
            super::super::list_type as *const (),
            super::super::ignored_state as *const (),
            super::super::driver_hint as *const (),
        ]
    }

    /// Every method the list table implements is written down by a list
    /// whose calls are written down, or is one of [`kept_as_is`]: a method
    /// added to the table later and not written down would reach the front
    /// list, which has no host list, and its call would be lost.
    #[test]
    fn every_implemented_list_method_is_written_down_or_kept_on_purpose() {
        let missing = object::d3d12_object(object::missing_table::<LIST, 160>());
        let kept = kept_as_is();
        for newer in [false, true] {
            let plain = super::super::list_table(newer);
            let thin = table(newer);
            for slot in 0..160 {
                if plain[slot] == missing[slot] {
                    assert_eq!(thin[slot], missing[slot], "slot {slot} (newer {newer}) is new in the thin table only");
                    continue;
                }
                if kept.contains(&plain[slot]) {
                    continue;
                }
                assert_ne!(
                    thin[slot], plain[slot],
                    "slot {slot} (newer {newer}): implemented by the list table but not written down (thin::MINE)"
                );
            }
        }
    }
}

#[cfg(test)]
mod table_lock_tests {
    use super::*;

    /// No lock of table `i` is held for writing.
    fn free(i: usize) -> bool {
        LOCKS[i][..lanes()].iter().all(|s| s.0.try_read().is_ok())
    }

    #[test]
    fn a_rewrite_keeps_draws_from_the_tables_it_writes_and_no_others() {
        // Outside a rewrite nothing is taken.
        table_writing(6);
        assert!(free(6));
        let rewrite = Rewriting::begin();
        assert!(free(6) && free(9));
        table_writing(6);
        table_writing(6);
        assert!(!free(6) && free(9));
        // A second table of the same rewrite (a block's setter binding another).
        table_writing(9);
        assert!(!free(6) && !free(9));
        drop(rewrite);
        assert!(free(6) && free(9) && !rewriting());
    }
}

#[cfg(test)]
mod upload_tests {
    use super::super::*;

    fn closed_list() -> Box<List> {
        let mut list = Box::new(List {
            object: Object::new(&NEWER_LIST_FUNCTIONS),
            kind: 0,
            put: [0; 5],
            reserved: [0; 64],
            graphics_root_headers: [0; 128],
            compute_root_headers: [0; 128],
            pipeline_shadow: [0; 8],
            newer: [0; 256],
            uploads: Default::default(),
            host: None,
            state: Default::default(),
            earlier: Vec::new(),
            gate: Vec::new(),
            taken: std::sync::atomic::AtomicBool::new(false),
            worked: std::sync::atomic::AtomicBool::new(false),
            syncs: std::sync::atomic::AtomicU32::new(0),
            thin: thin::Front::default(),
        });
        list.thin.closed = true;
        list
    }

    /// A list closed (or never recorded) still gets a block, aligned and
    /// kept until its next reset, as without the deferral: the title reads
    /// through the pointer it is given.
    #[test]
    fn a_closed_list_still_gets_an_upload_block() {
        let list = closed_list();
        let this: This = (&*list as *const List).cast();
        let place = super::allocate_upload(this, 100, 256);
        assert!(!place.is_null());
        assert_eq!(place as usize % 256, 0);
        // SAFETY: 100 bytes were handed out.
        unsafe { std::ptr::write_bytes(place, 0xab, 100) };
        assert_eq!(list.thin.unrecorded.len(), 1);
        assert!(list.thin.words.is_empty(), "nothing is written down on a closed list");
    }

    #[test]
    fn deferred_recording_pins_com_objects_until_drop() {
        use std::sync::atomic::{AtomicBool, Ordering};
        #[repr(C)]
        struct Dummy {
            object: Object,
            dropped: *const AtomicBool,
        }
        impl Drop for Dummy {
            fn drop(&mut self) {
                unsafe { (*self.dropped).store(true, Ordering::SeqCst) };
            }
        }
        extern "system" fn dummy_release(this: This) -> u32 {
            object::release_boxed::<Dummy>(this)
        }
        static DUMMY_TABLE: Table<8> = {
            let mut f = object::missing_table::<{ object::PIPELINE }, 8>();
            f[2] = dummy_release as *const ();
            Table(f)
        };

        let dropped = AtomicBool::new(false);
        let dummy = Box::into_raw(Box::new(Dummy {
            object: Object::new(&DUMMY_TABLE),
            dropped: &dropped,
        }))
        .cast_const()
        .cast::<Object>();
        object::add_ref(dummy); // title's initial ref = 1

        let mut list = closed_list();
        let this: This = (&*list as *const List).cast();
        // Closed list must not retain.
        list.thin.retain(dummy);
        assert!(list.thin.refs.is_empty());

        // Begin a recording and bind `dummy` as pipeline.
        list.thin.begin(0, dummy);
        // Repeated consecutive bind is deduplicated (still 1 retained ref).
        super::set_pipeline(this, dummy);
        assert_eq!(list.thin.refs.len(), 1);

        // Simulate title releasing its own reference while the deferred recording is still live!
        assert_eq!(dummy_release(dummy), 1);
        assert!(!dropped.load(Ordering::SeqCst), "recording must keep COM object alive");

        // Leaving/dropping the recording must release the pinned ref and free `Dummy`.
        list.thin.leave();
        assert!(dropped.load(Ordering::SeqCst), "pinned COM object must be released when recording ends");
    }

    #[test]
    fn put_with_packs_unaligned_blobs_with_zero_trailing_padding() {
        let mut list = closed_list();
        list.thin.begin(0, std::ptr::null());
        list.thin.words.clear();
        // Pre-dirty spare capacity so any missed tail-zero would show up as 0xAA.
        list.thin.words.resize(128, 0xaaaa_aaaa_aaaa_aaaa);
        list.thin.words.clear();

        let lengths = [0usize, 1, 3, 7, 8, 9, 13, 16, 25];
        let mut blobs_owned: Vec<Vec<u8>> = Vec::new();
        for (idx, &len) in lengths.iter().enumerate() {
            blobs_owned.push((0..len).map(|i| ((idx * 31 + i + 1) & 0xff) as u8).collect());
        }
        let blob_refs: Vec<&[u8]> = blobs_owned.iter().map(Vec::as_slice).collect();
        let args = [0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888u64];
        list.thin.put_with(0x0042, &args, &blob_refs);

        let expected_payload: usize = args.len() + lengths.iter().map(|l| l.div_ceil(8)).sum::<usize>();
        assert_eq!(list.thin.words.len(), 1 + expected_payload);
        assert_eq!(list.thin.words[0], 0x0042 | (expected_payload as u64) << 16);
        assert_eq!(&list.thin.words[1..3], &args);

        let mut cursor = 3usize;
        for blob in &blobs_owned {
            let wcount = blob.len().div_ceil(8);
            let word_slice = &list.thin.words[cursor..cursor + wcount];
            let byte_slice = unsafe { std::slice::from_raw_parts(word_slice.as_ptr().cast::<u8>(), wcount * 8) };
            assert_eq!(&byte_slice[..blob.len()], blob.as_slice());
            assert!(
                byte_slice[blob.len()..].iter().all(|&b| b == 0),
                "trailing padding bytes for len={} must be zeroed",
                blob.len()
            );
            cursor += wcount;
        }
        list.thin.leave();
    }

    #[test]
    fn retain_cache_deduplicates_interleaved_com_objects_and_preserves_capacity() {
        use std::sync::atomic::{AtomicU32, Ordering};
        #[repr(C)]
        struct CounterObj {
            object: Object,
            drops: *const AtomicU32,
        }
        impl Drop for CounterObj {
            fn drop(&mut self) {
                unsafe { (*self.drops).fetch_add(1, Ordering::SeqCst) };
            }
        }
        extern "system" fn counter_release(this: This) -> u32 {
            object::release_boxed::<CounterObj>(this)
        }
        static COUNTER_TABLE: Table<8> = {
            let mut f = object::missing_table::<{ object::PIPELINE }, 8>();
            f[2] = counter_release as *const ();
            Table(f)
        };

        let drops = AtomicU32::new(0);
        // The 32-entry cache is direct-mapped on a hash of the object address,
        // so four arbitrary allocations can share a slot and legitimately
        // grow `refs` (this made the test flaky under the parallel harness).
        // Pick four objects whose addresses hash to distinct slots, releasing
        // the collided candidates, so the bound below is deterministic.
        let slot_of = |p: This| {
            (((p as usize >> 4) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 59) as usize
        };
        let mut objs: Vec<This> = Vec::with_capacity(4);
        let mut tries = 0u32;
        while objs.len() < 4 {
            tries += 1;
            assert!(tries < 4096, "no four objects in distinct retain-cache slots");
            let p = Box::into_raw(Box::new(CounterObj {
                object: Object::new(&COUNTER_TABLE),
                drops: &drops,
            }))
            .cast_const()
            .cast::<Object>();
            object::add_ref(p);
            if objs.iter().any(|&kept| slot_of(kept) == slot_of(p)) {
                counter_release(p);
            } else {
                objs.push(p);
            }
        }
        // Drops of the collided candidates are not what this test checks.
        let baseline = drops.load(Ordering::SeqCst);

        let mut list = closed_list();
        list.thin.begin(0, std::ptr::null());
        // Interleave 20 rounds of 4 distinct COM objects (80 calls total).
        for _ in 0..20 {
            for &obj in &objs {
                list.thin.retain(obj);
            }
        }
        // 32-entry direct-mapped cache should keep retained count well below 80
        // (typically exactly 4; at most 80 if hash collides, practically <= 8).
        assert!(
            list.thin.refs.len() <= 8,
            "expected 32-entry retain cache to deduplicate interleaved binds, got {} retains",
            list.thin.refs.len()
        );
        let cap_before = list.thin.refs.capacity();
        assert!(cap_before > 0);
        // Simulate releasing title refs while still pinned in Front::refs.
        for &obj in &objs {
            counter_release(obj);
        }
        assert_eq!(
            drops.load(Ordering::SeqCst) - baseline,
            0,
            "all objects must remain pinned"
        );
        list.thin.leave();
        assert_eq!(
            drops.load(Ordering::SeqCst) - baseline,
            4,
            "leave must release every pinned object"
        );
        assert!(list.thin.refs.is_empty());
        assert_eq!(list.thin.refs.capacity(), cap_before, "leave preserves refs capacity");
    }

    #[test]
    fn barrier_groups_encodes_stream_and_retains_resources() {
        use std::sync::atomic::{AtomicBool, Ordering};
        #[repr(C)]
        struct ResObj {
            object: Object,
            dropped: *const AtomicBool,
        }
        impl Drop for ResObj {
            fn drop(&mut self) {
                unsafe { (*self.dropped).store(true, Ordering::SeqCst) };
            }
        }
        extern "system" fn res_release(this: This) -> u32 {
            object::release_boxed::<ResObj>(this)
        }
        static RES_TABLE: Table<8> = {
            let mut f = object::missing_table::<{ object::RESOURCE }, 8>();
            f[2] = res_release as *const ();
            Table(f)
        };

        let tex_dropped = AtomicBool::new(false);
        let buf_dropped = AtomicBool::new(false);
        let tex = Box::into_raw(Box::new(ResObj { object: Object::new(&RES_TABLE), dropped: &tex_dropped }))
            .cast_const()
            .cast::<Object>();
        let buf = Box::into_raw(Box::new(ResObj { object: Object::new(&RES_TABLE), dropped: &buf_dropped }))
            .cast_const()
            .cast::<Object>();
        object::add_ref(tex);
        object::add_ref(buf);

        let global_rec = [0x11u8; 16];
        let mut tex_rec = [0x22u8; 64];
        tex_rec[24..24 + size_of::<usize>()].copy_from_slice(&(tex as usize).to_ne_bytes());
        let mut buf_rec = [0x33u8; 40];
        buf_rec[16..16 + size_of::<usize>()].copy_from_slice(&(buf as usize).to_ne_bytes());

        let groups = [
            super::Group { kind: 0, count: 1, records: global_rec.as_ptr() },
            super::Group { kind: 1, count: 1, records: tex_rec.as_ptr() },
            super::Group { kind: 2, count: 1, records: buf_rec.as_ptr() },
        ];

        let mut list = closed_list();
        let this: This = (&*list as *const List).cast();
        list.thin.begin(0, std::ptr::null());
        list.thin.words.clear();

        super::barrier_groups(this, groups.len() as u32, groups.as_ptr().cast());

        // Expected payload: 2 ([count, 1]) + 3 heads + 2 (16B) + 8 (64B) + 5 (40B) = 20 words.
        assert_eq!(list.thin.words.len(), 21);
        assert_eq!(list.thin.words[0], super::BARRIER_GROUPS | (20u64 << 16));
        assert_eq!(list.thin.words[1], 3);
        assert_eq!(list.thin.words[2], 1);
        assert_eq!(list.thin.words[3], 1u64 << 32);
        assert_eq!(list.thin.words[4], 1u64 | (1u64 << 32));
        assert_eq!(list.thin.words[5], 2u64 | (1u64 << 32));
        assert_eq!(list.thin.refs.len(), 2);

        // Repeat the same call: retain cache deduplicates both resources.
        super::barrier_groups(this, groups.len() as u32, groups.as_ptr().cast());
        assert_eq!(list.thin.refs.len(), 2);

        res_release(tex);
        res_release(buf);
        assert!(!tex_dropped.load(Ordering::SeqCst));
        assert!(!buf_dropped.load(Ordering::SeqCst));
        list.thin.leave();
        assert!(tex_dropped.load(Ordering::SeqCst));
        assert!(buf_dropped.load(Ordering::SeqCst));
    }

    #[test]
    fn submitted_fast_path_handles_done_front_and_plain_null_lists() {
        let mut front_list = closed_list();
        front_list.object = Object::new(&NEWER_THIN_FUNCTIONS);
        front_list.thin.begin(0, std::ptr::null());
        // Mark the recording already done with a synthetic back pointer so we
        // test the lock-free fast path in `submitted()` without spawning workers.
        let fake_back: This = 0x1234_5670usize as This;
        {
            let rec = front_list.thin.recording.as_ref().unwrap();
            rec.back_ptr.store(fake_back as usize, std::sync::atomic::Ordering::Release);
            rec.done.store(true, std::sync::atomic::Ordering::Release);
            front_list.thin.closed = true;
        }
        let front_this: This = (&*front_list as *const List).cast();
        let plain_null: This = std::ptr::null();
        let out = super::submitted(&[plain_null, front_this]);
        assert_eq!(out, vec![plain_null, fake_back]);
        front_list.thin.leave();
    }
}
