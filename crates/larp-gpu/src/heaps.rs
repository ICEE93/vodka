//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), and a list's indirect arguments. Host copies of
//! title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too.
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released, but for one spare of each kind kept
//! empty for the next buffers (up to six upload heaps kept while there is
//! RAM for them with `LARP_UPLOAD_AHEAD`): made and let go every frame, they would
//! otherwise make and release a heap at the boundary. When memory use
//! reaches the target on a tight-budget card, the sweep can release a card
//! spare that has stayed empty for several seconds. A heap's number stays
//! its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **The lock.** `POOLS` protects the table of heaps and their free pieces.
//! The driver call that makes a heap is made outside `POOLS`; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).
//! The upload pool asks `crate::ahead` for a heap before its next arena
//! needs room and hands it empty heaps to release.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// A heap's size, and the largest buffer cut from one (larger ones are
/// committed, as before).
pub(crate) const HEAP: u64 = 128 << 20;
const MOST: u64 = 32 << 20;
/// A card heap's size where the card's budget is tight
/// (`crate::cardmem::tight_budget`). Streamed geometry's chunks and ray
/// tracing's come and go with the world; what leaves makes holes in heaps
/// that others still lie in, and a heap goes back to the system only when
/// it is empty. A heap of a quarter the size empties that much sooner: a
/// session on an 8 GB card stood at 700 to 840 MB free in card heaps of
/// [`HEAP`] with the card's use 2 GB past its budget. No smaller than
/// [`MOST`], the largest piece.
const HEAP_COMPACT: u64 = 32 << 20;

/// The size of the next heap of `kind`: [`HEAP`], or on a tight-budget card
/// [`HEAP_COMPACT`] for the card's; `LARP_BUF_HEAP_MB` (32 to 256) names
/// the card's for the run.
fn select_heap_size(override_mb: Option<&str>, kind: Kind, tight_budget: bool) -> u64 {
    if kind != Kind::Card {
        return HEAP;
    }
    if let Some(raw) = override_mb
        && let Ok(mb) = raw.trim().parse::<u64>()
        && (MOST >> 20..=256).contains(&mb)
    {
        return mb << 20;
    }
    if tight_budget { HEAP_COMPACT } else { HEAP }
}

fn heap_size(kind: Kind) -> u64 {
    static ASKED: std::sync::LazyLock<Option<String>> =
        std::sync::LazyLock::new(|| std::env::var("LARP_BUF_HEAP_MB").ok());
    let size = select_heap_size(ASKED.as_deref(), kind, kind == Kind::Card && crate::cardmem::tight_budget());
    if kind == Kind::Card && size != HEAP {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(
                "placed buffers: card heaps of {} MiB (LARP_BUF_HEAP_MB; {} MiB where the budget is not tight)",
                size >> 20,
                HEAP >> 20
            );
        });
    }
    size
}
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;
/// Let buffers made every frame keep reusing the spare under pressure.
const SPARE_IDLE_MS: u64 = 5_000;

/// Where a buffer's memory is and how it is reached.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
}

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        if self == Kind::Card { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc }
    }
}

struct Heap {
    heap: ID3D12Heap,
    /// Free pieces: offset to length, none touching another.
    free: BTreeMap<u64, u64>,
    /// Their bytes.
    free_bytes: u64,
    /// When a DEFAULT heap became completely free, cleared on reuse.
    empty_since: Option<u64>,
    /// Its size ([`heap_size`] when it was made).
    size: u64,
}

impl Heap {
    fn empty(&self) -> bool {
        self.free_bytes == self.size
    }
}

#[derive(Default)]
struct Pool {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap>>,
    /// Said once: no more heaps of this kind can be made.
    refused: bool,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

static POOLS: Mutex<[Pool; 4]> = Mutex::new([
    Pool { heaps: Vec::new(), refused: false },
    Pool { heaps: Vec::new(), refused: false },
    Pool { heaps: Vec::new(), refused: false },
    Pool { heaps: Vec::new(), refused: false },
]);

/// Buffers placed, pieces given back, lifetime tags refused, heaps released.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn pools() -> std::sync::MutexGuard<'static, [Pool; 4]> {
    POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A heap of `kind` made: the driver call, counted and noted; `None` where the host refuses. With
/// `latch`, the kind is committed from then on ([`refuse`]); a heap made ahead does not latch: its
/// failure stops nothing but itself.
fn create(device: &ID3D12Device, kind: Kind, latch: bool) -> Option<(ID3D12Heap, u64)> {
    let size = heap_size(kind);
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: match kind {
            Kind::Card => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { device.CreateHeap(&desc, &mut heap) };
    let code = made.as_ref().err().map_or(HRESULT(0), |e| e.code());
    let Some(heap) = made.ok().and(heap) else {
        refuse(&mut pools()[kind as usize], kind, latch, code);
        return None;
    };
    crate::made::at("heap of placed buffers", size);
    crate::hostmem::heap_of_pieces(kind.place(), size);
    crate::host::name(&heap, || "a heap of placed buffers".into());
    Some((heap, size))
}

/// Said once per kind: a heap refused for want of memory for now; the next
/// miss tries again ([`refuse`]).
static OUT_OF_MEMORY_SAID: [std::sync::Once; 4] = [const { std::sync::Once::new() }; 4];

/// Whether a refused heap commits its kind from then on: a refusal that is not
/// the memory being out for now does; the next try will not fare better. Out
/// of memory it may come back, so the kind stays open and a later miss asks
/// again ([`refuse`]).
fn latches(code: HRESULT) -> bool {
    code != windows::Win32::Foundation::E_OUTOFMEMORY
}

/// A heap of `kind` the host refused to make: with `latch`, the kind is committed from then on
/// (said once), unless the refusal is the memory being out for now; without, said once and nothing
/// else.
fn refuse(pool: &mut Pool, kind: Kind, latch: bool, code: HRESULT) {
    if latch && latches(code) {
        if !pool.refused {
            pool.refused = true;
            tracing::warn!(kind = kind as usize, "no heap for placed buffers: buffers of this kind are committed from now on");
        }
    } else if latch {
        OUT_OF_MEMORY_SAID[kind as usize].call_once(|| {
            tracing::warn!(
                kind = kind as usize,
                "a heap for placed buffers could not be made: out of memory for now, the next is tried when needed"
            )
        });
    } else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(kind = kind as usize, "a heap made ahead could not be made: the next is made when needed (said once)")
        });
    }
}

/// The worker holds this through publishing its arena, and an inline
/// maker holds it through the queue recheck and installation. Wait before
/// taking `QUEUE`, `NEXT` or `POOLS`; the worker may need those results.
pub(crate) struct UploadCreation(Mutex<()>);
pub(crate) struct UploadClaim {
    _guard: std::sync::MutexGuard<'static, ()>,
}
pub(crate) static UPLOAD_CREATE: UploadCreation = UploadCreation(Mutex::new(()));

impl UploadCreation {
    pub(crate) fn claim(&'static self) -> UploadClaim {
        UploadClaim { _guard: self.0.lock().unwrap_or_else(|e| e.into_inner()) }
    }

    pub(crate) fn try_claim(&'static self) -> Option<UploadClaim> {
        let guard = match self.0.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        Some(UploadClaim { _guard: guard })
    }
}

#[derive(Clone, Copy)]
enum Growth<'a> {
    Existing,
    Inline(Option<&'a UploadClaim>),
}

/// A piece of `len` bytes, from the fullest heap with a free piece that
/// long, first fit within it. A miss can make a heap outside `POOLS`.
#[track_caller]
fn take(
    device: &ID3D12Device,
    kind: Kind,
    len: u64,
    growth: Growth<'_>,
) -> Option<(ID3D12Heap, usize, u64)> {
    let find = || {
        let mut pools = pools();
        let pool = &mut pools[kind as usize];
        let found = take_free(pool, len);
        if found.is_some() {
            if matches!(growth, Growth::Inline(_)) {
                reserve_ahead(kind, pool);
            }
        } else if pool.refused {
            return Err(());
        }
        Ok(found)
    };
    if let Some(found) = find().ok()? {
        return Some(found);
    }
    let Growth::Inline(claim) = growth else { return None };
    // An ordinary upload tries the free list first, like other buffers.
    // On a miss it shares the worker's claim and checks the list again.
    let acquired = (kind == Kind::Upload && claim.is_none() && upload_ahead()).then(|| UPLOAD_CREATE.claim());
    if acquired.is_some() && let Some(found) = find().ok()? {
        return Some(found);
    }
    let (heap, size) = create(device, kind, true)?;
    if kind == Kind::Upload {
        crate::ahead::count(crate::ahead::counter::UPLOAD_HEAP_INLINE);
    }
    let mut free = BTreeMap::new();
    if size > len {
        free.insert(len, size - len);
    }
    let made = Heap { heap: heap.clone(), free, free_bytes: size - len, empty_since: None, size };
    let mut pools = pools();
    let pool = &mut pools[kind as usize];
    let number = put_in(pool, made);
    if kind == Kind::Upload {
        crate::texevents::upload_room();
    }
    reserve_ahead(kind, pool);
    Some((heap, number, 0))
}

fn take_free(pool: &mut Pool, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let (_, i, at, n) = pool.heaps.iter().enumerate().filter_map(|(i, h)| {
        let h = h.as_ref()?;
        let (&at, &n) = h.free.iter().find(|&(_, &n)| n >= len)?;
        Some((h.free_bytes, i, at, n))
    }).min_by_key(|&(free, ..)| free)?;
    let h = pool.heaps[i].as_mut()?;
    h.free.remove(&at);
    if n > len {
        h.free.insert(at + len, n - len);
    }
    h.free_bytes -= len;
    h.empty_since = None;
    Some((h.heap.clone(), i, at))
}

pub(crate) fn upload_ahead() -> bool {
    crate::perf_flags::upload_ahead() && crate::ahead::running()
}

/// Puts a made heap in the pool, in the first free number.
fn put_in(pool: &mut Pool, made: Heap) -> usize {
    match pool.heaps.iter().position(Option::is_none) {
        Some(i) => {
            pool.heaps[i] = Some(made);
            i
        }
        None => {
            pool.heaps.push(Some(made));
            pool.heaps.len() - 1
        }
    }
}

/// At most this many heaps of upload memory (2 GiB of the PC's memory) are made ahead.
const AHEAD_MOST: usize = 16;

/// Whether a heap of `pool` has a free piece of `MOST` bytes (an upload arena's).
fn has_room(pool: &Pool) -> bool {
    pool.heaps.iter().flatten().any(|h| h.free.values().any(|&n| n >= MOST))
}

/// `LARP_UPLOAD_AHEAD`: where no heap of upload memory has a piece of `MOST` bytes free, the
/// thread of memory made ahead is asked for one ([`make_upload_ahead`]), so that the next buffer
/// finds it (`take` would make it, 16 to 74 ms, in the title's or a storage thread). The caller
/// holds `POOLS`; asking takes no lock.
fn reserve_ahead(kind: Kind, pool: &Pool) {
    if kind != Kind::Upload || !upload_ahead() || crate::texevents::arena_discarded()
        || pool.refused || has_room(pool)
    {
        return;
    }
    if pool.heaps.iter().flatten().count() < AHEAD_MOST {
        crate::ahead::want(crate::ahead::Job::UploadHeap);
    }
}

/// The worker's next step, by whether a free range can already satisfy an
/// arena. At the cap, demand stays pending for a returned range.
#[derive(Debug, PartialEq, Eq)]
enum UploadNeed {
    Room,
    Wait,
    Make,
}

fn upload_need(room: bool, refused: bool, heaps: usize) -> UploadNeed {
    if room {
        UploadNeed::Room
    } else if refused || heaps >= AHEAD_MOST {
        UploadNeed::Wait
    } else {
        UploadNeed::Make
    }
}

/// Makes an upload heap if one is still needed, then gives a waiting arena
/// its chance to take the room before the claim is let go.
pub(crate) fn make_upload_ahead() -> crate::ahead::Step {
    use crate::ahead::Step;
    let Some(claim) = UPLOAD_CREATE.try_claim() else { return Step::Later };
    if !crate::ahead::ram_ok() || crate::texevents::arena_discarded() {
        return Step::Done;
    }
    let need = {
        let pools = pools();
        let pool = &pools[Kind::Upload as usize];
        upload_need(has_room(pool), pool.refused, pool.heaps.iter().flatten().count())
    };
    match need {
        UploadNeed::Room => return crate::texevents::fill_waiting_arena(&claim),
        UploadNeed::Wait => return Step::Done,
        UploadNeed::Make if !crate::ahead::refresh_ram_grow_ok() => return Step::Done,
        UploadNeed::Make => {}
    }
    let made = crate::host::host_if_initialized().and_then(|host| create(&host.device, Kind::Upload, false));
    let Some((heap, size)) = made else { return Step::Failed };
    let surplus = {
        let mut pools = pools();
        let pool = &mut pools[Kind::Upload as usize];
        if pool.heaps.iter().flatten().filter(|h| h.empty()).count() >= UPLOAD_KEEP {
            // Pieces given back meanwhile filled the empty-heap allowance.
            Some(heap)
        } else {
            put_in(pool, Heap { heap, free: BTreeMap::from([(0, size)]), free_bytes: size, empty_since: None, size });
            None
        }
    };
    if surplus.is_none() {
        crate::ahead::count(crate::ahead::counter::UPLOAD_HEAP_AHEAD);
    }
    let step = crate::texevents::fill_waiting_arena(&claim);
    drop(claim);
    if let Some(heap) = surplus {
        release_heap(Kind::Upload, heap, size);
        crate::ahead::count(crate::ahead::counter::UPLOAD_RELEASED_AHEAD);
    }
    step
}

/// Upload heaps kept, empty, with `LARP_UPLOAD_AHEAD`: the uploads that wait for a submission
/// (`texevents`' `BOUND`, 256 MiB) fill two; the arenas in use, waiting and retiring, and the
/// upload buffers of their own one more; the other users of upload memory and slack three. That is
/// 768 MiB of the PC's memory at most.
const UPLOAD_KEEP: usize = 6;

/// Whether an emptied heap of `kind` stays, with `heaps` heaps of the kind (it included), with
/// `ahead` (`LARP_UPLOAD_AHEAD` and its thread) and the host's RAM above its floor.
fn keeps_empty(kind: Kind, ahead: bool, heaps: usize, ram_ok: bool) -> bool {
    kind == Kind::Upload && ahead && ram_ok && heaps <= UPLOAD_KEEP
}

/// Upload heaps handed to the thread of memory made ahead for their release, and those it is
/// releasing now. A leaf lock.
struct Handed {
    queue: Vec<ID3D12Heap>,
    releasing: usize,
}

static HANDED: Mutex<Handed> = Mutex::new(Handed { queue: Vec::new(), releasing: 0 });

/// At most this many upload heaps wait for their release or are being released (512 MiB).
const HANDED_MOST: usize = 4;

fn handed() -> std::sync::MutexGuard<'static, Handed> {
    HANDED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether one more heap may be handed over.
fn has_slot(h: &Handed) -> bool {
    h.queue.len() + h.releasing < HANDED_MOST
}

/// An emptied upload heap, out of `POOLS` (the caller let the lock go): to the thread of memory
/// made ahead if it runs and has a slot, released here otherwise (as before).
fn hand_or_release(heap: ID3D12Heap) {
    let left = if crate::perf_flags::upload_ahead() && crate::ahead::running() {
        let mut h = handed();
        if has_slot(&h) {
            h.queue.push(heap);
            None
        } else {
            Some(heap)
        }
    } else {
        Some(heap)
    };
    match left {
        None => {
            crate::ahead::want(crate::ahead::Job::Release);
        }
        Some(heap) => release_heap(Kind::Upload, heap, HEAP),
    }
}

/// Gives a heap's slot back when its release is over (an unwind included).
struct Slot;

impl Drop for Slot {
    fn drop(&mut self) {
        handed().releasing -= 1;
    }
}

/// `crate::ahead`'s job: one upload heap handed over is released; more to do while others wait.
pub(crate) fn release_one() -> crate::ahead::Step {
    let heap = {
        let mut h = handed();
        let Some(heap) = h.queue.pop() else { return crate::ahead::Step::Done };
        h.releasing += 1;
        heap
    };
    let _slot = Slot;
    release_heap(Kind::Upload, heap, HEAP);
    crate::ahead::count(crate::ahead::counter::UPLOAD_RELEASED_AHEAD);
    if handed().queue.is_empty() { crate::ahead::Step::Done } else { crate::ahead::Step::More }
}

/// The bytes of upload heaps waiting for their release or being released.
pub(crate) fn handed_bytes() -> u64 {
    let h = handed();
    (h.queue.len() + h.releasing) as u64 * HEAP
}

/// Under the host's RAM floor even the last empty upload heap can go.
pub(crate) fn trim_empty_upload_heaps() {
    let empty = {
        let mut pools = pools();
        pools[Kind::Upload as usize].heaps.iter_mut()
            .filter(|h| h.as_ref().is_some_and(Heap::empty))
            .filter_map(Option::take)
            .collect::<Vec<_>>()
    };
    for h in empty {
        crate::ahead::count(crate::ahead::counter::UPLOAD_TRIMMED);
        hand_or_release(h.heap);
    }
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: Kind, heap: usize, at: u64, len: u64, wake_arena: bool) {
    put_back(kind, heap, at, len, wake_arena);
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

/// A piece free again: joined with the free pieces beside it. A heap it
/// leaves empty is released unless it is its kind's spare (module comment,
/// "Heaps go back").
fn put_back(kind: Kind, heap: usize, mut at: u64, mut len: u64, wake_arena: bool) {
    let released = {
        let mut pools = pools();
        let pool = &mut pools[kind as usize];
        let Some(Some(h)) = pool.heaps.get_mut(heap) else { return };
        h.free_bytes += len;
        if let Some((&before, &n)) = h.free.range(..at).next_back()
            && before + n == at
        {
            h.free.remove(&before);
            at = before;
            len += n;
        }
        if let Some(&n) = h.free.get(&(at + len)) {
            h.free.remove(&(at + len));
            len += n;
        }
        h.free.insert(at, len);
        if wake_arena && kind == Kind::Upload && len >= MOST {
            // A waiting arena can use the piece even if the heap is still in use.
            crate::texevents::upload_room();
        }
        if !h.empty() {
            return;
        }
        if kind == Kind::Card {
            h.empty_since = Some(crate::host::now_ms());
        }
        if pool.heaps.iter().enumerate().any(|(i, h)| i != heap && h.as_ref().is_some_and(Heap::empty)) {
            let ahead = crate::perf_flags::upload_ahead() && crate::ahead::running();
            if keeps_empty(kind, ahead, pool.heaps.iter().flatten().count(), crate::ahead::ram_ok()) {
                crate::ahead::count(crate::ahead::counter::UPLOAD_KEPT);
                None
            } else {
                pool.heaps[heap].take()
            }
        } else {
            None
        }
    };
    // The driver's release is after the lock, on the worker when it has room.
    if let Some(h) = released {
        if kind == Kind::Upload {
            hand_or_release(h.heap);
        } else {
            release_heap(kind, h.heap, h.size);
        }
    }
}

fn release_heap(kind: Kind, heap: ID3D12Heap, size: u64) {
    crate::hostmem::heap_of_pieces_gone(kind.place(), size);
    COUNT[3].fetch_add(1, Ordering::Relaxed);
    if kind == Kind::Upload {
        crate::ahead::count(crate::ahead::counter::UPLOAD_RELEASED);
    }
    drop(heap);
}

fn spare_idle(empty_since: Option<u64>, now: u64) -> bool {
    empty_since.is_some_and(|since| now.saturating_sub(since) >= SPARE_IDLE_MS)
}

/// Releases a cold, fully empty DEFAULT heap under local memory pressure.
/// The pool lock covers the age check and removal, so a racing allocation
/// either gets the heap and clears its age or searches for another one.
pub(crate) fn trim_idle_card_spare() {
    if !crate::cardmem::tight_budget() || !crate::cardmem::figures().is_some_and(|f| f.used >= f.target()) {
        return;
    }
    let now = crate::host::now_ms();
    let released = {
        let mut pools = pools();
        pools[Kind::Card as usize].heaps.iter_mut()
            .find(|h| h.as_ref().is_some_and(|h| spare_idle(h.empty_since, now)))
            .and_then(Option::take)
    };
    if let Some(h) = released {
        release_heap(Kind::Card, h.heap, h.size);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upload heaps only, with the switch and its thread, above the RAM floor, up to the cap.
    #[test]
    fn an_upload_claim_excludes_a_second_maker_until_publication() {
        static CREATE: UploadCreation = UploadCreation(Mutex::new(()));
        let next = Mutex::new(None);
        std::thread::scope(|scope| {
            let worker = CREATE.try_claim().unwrap();
            let (waiting, wait) = std::sync::mpsc::sync_channel(0);
            let next = &next;
            let caller = scope.spawn(move || {
                assert!(CREATE.try_claim().is_none());
                waiting.send(()).unwrap();
                let _claim = CREATE.claim();
                next.lock().unwrap().take()
            });
            wait.recv().unwrap();
            *next.lock().unwrap() = Some(MOST);
            drop(worker);
            assert_eq!(caller.join().unwrap(), Some(MOST));
        });
        assert!(CREATE.try_claim().is_some());
    }

    #[test]
    fn the_upload_heap_cap_waits_for_room_without_growing() {
        assert_eq!(upload_need(false, false, AHEAD_MOST - 1), UploadNeed::Make);
        assert_eq!(upload_need(false, false, AHEAD_MOST), UploadNeed::Wait);
        assert_eq!(upload_need(true, false, AHEAD_MOST), UploadNeed::Room);
        assert_eq!(upload_need(false, true, 0), UploadNeed::Wait);
        assert_eq!(upload_need(true, true, AHEAD_MOST), UploadNeed::Room);
    }

    #[test]
    fn a_failed_speculative_placement_returns_the_range_without_waking_itself() {
        use std::cell::RefCell;

        struct Released<'a>(&'static str, &'a RefCell<Vec<&'static str>>);
        impl Drop for Released<'_> {
            fn drop(&mut self) {
                self.1.borrow_mut().push(self.0);
            }
        }

        // Stand in for the resource and its COM return tag. The caller's
        // reference to the tag lasts until finish_placement returns.
        struct Tag<'a> {
            wake: &'a AtomicBool,
            released: &'a RefCell<Vec<&'static str>>,
        }
        impl Drop for Tag<'_> {
            fn drop(&mut self) {
                let mut released = self.released.borrow_mut();
                released.push("piece");
                if self.wake.load(Ordering::Relaxed) {
                    released.push("wake");
                }
            }
        }

        for tagged in [Err(windows::Win32::Foundation::E_FAIL.into()), Ok(())] {
            let was_tagged = tagged.is_ok();
            let wake = AtomicBool::new(false);
            let released = RefCell::new(Vec::new());
            let heap = Released("heap", &released);
            let tag = Tag { wake: &wake, released: &released };
            let buffer = Released("buffer", &released);
            let mut mapped = false;
            let made = finish_placement(buffer, tagged, &wake, |buffer| {
                mapped = true;
                drop(buffer);
                None::<()>
            });
            assert_eq!(mapped, was_tagged);
            assert!(matches!(made, Existing::Failed));
            assert_eq!(&*released.borrow(), &["buffer"]);
            drop(tag);
            drop(heap);
            assert_eq!(&*released.borrow(), &["buffer", "piece", "heap"]);
        }

        let wake = AtomicBool::new(false);
        let released = RefCell::new(Vec::new());
        let tag = Tag { wake: &wake, released: &released };
        let buffer = Released("buffer", &released);
        let made = finish_placement(buffer, Ok(()), &wake, Some);
        assert!(matches!(made, Existing::Placed(_)));
        drop(made);
        drop(tag);
        assert_eq!(&*released.borrow(), &["buffer", "piece", "wake"]);
    }

    #[test]
    fn empty_upload_heaps_are_kept_up_to_the_cap() {
        let up = Kind::Upload;
        assert!(keeps_empty(up, true, UPLOAD_KEEP, true));
        assert!(!keeps_empty(up, true, UPLOAD_KEEP + 1, true));
        assert!(!keeps_empty(up, false, 1, true));
        assert!(!keeps_empty(up, true, 1, false));
        for kind in [Kind::Card, Kind::ReadBack, Kind::Shared] {
            assert!(!keeps_empty(kind, true, 1, true));
        }
    }

    /// A heap made ahead that fails does not stop placed buffers of its kind; a take's does.
    #[test]
    fn only_a_latching_refusal_commits_the_kind() {
        use windows::Win32::Foundation::E_FAIL;
        let mut pool = Pool::default();
        refuse(&mut pool, Kind::Upload, false, E_FAIL);
        assert!(!pool.refused);
        refuse(&mut pool, Kind::Upload, true, E_FAIL);
        assert!(pool.refused);
    }

    /// Out of memory may pass, so it does not commit the kind: the next miss tries again. Any other
    /// refusal does.
    #[test]
    fn only_a_refusal_that_is_not_out_of_memory_commits_the_kind() {
        use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};
        assert!(!latches(E_OUTOFMEMORY));
        assert!(latches(E_INVALIDARG));
        let mut pool = Pool::default();
        refuse(&mut pool, Kind::Card, true, E_OUTOFMEMORY);
        assert!(!pool.refused);
        refuse(&mut pool, Kind::Card, true, E_INVALIDARG);
        assert!(pool.refused);
    }

    /// The slots count the heaps being released as well as those waiting.
    #[test]
    fn handed_heaps_are_bounded_with_those_being_released() {
        let mut h = Handed { queue: Vec::new(), releasing: HANDED_MOST - 1 };
        assert!(has_slot(&h));
        h.releasing = HANDED_MOST;
        assert!(!has_slot(&h));
    }

    #[test]
    fn trim_requires_a_continuously_empty_spare() {
        assert!(!spare_idle(None, 20_000));
        assert!(!spare_idle(Some(1_000), 999));
        assert!(!spare_idle(Some(1_000), 1_000 + SPARE_IDLE_MS - 1));
        assert!(spare_idle(Some(1_000), 1_000 + SPARE_IDLE_MS));
        assert!(!spare_idle(Some(6_001), 6_001));
    }

    #[test]
    fn card_heaps_are_compact_on_a_tight_budget_only() {
        assert_eq!(select_heap_size(None, Kind::Card, true), HEAP_COMPACT);
        assert_eq!(select_heap_size(None, Kind::Card, false), HEAP);
        assert_eq!(select_heap_size(None, Kind::Upload, true), HEAP);
        assert_eq!(select_heap_size(Some(" 64 "), Kind::Card, true), 64 << 20);
        assert_eq!(select_heap_size(Some("64"), Kind::ReadBack, true), HEAP);
        // No smaller than the largest piece, no larger than 256 MiB.
        assert_eq!(select_heap_size(Some("16"), Kind::Card, true), HEAP_COMPACT);
        assert_eq!(select_heap_size(Some("512"), Kind::Card, false), HEAP);
        assert!(HEAP_COMPACT >= MOST && HEAP_COMPACT.is_multiple_of(STEP));
    }
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
    /// A speculative buffer wakes a waiting arena only after it maps.
    wake_arena: AtomicBool,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            give(piece.kind, piece.heap, piece.at, piece.len, piece.wake_arena.load(Ordering::Relaxed));
        }
        left
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    place(device, kind, pool, size, state, flags, Growth::Inline(None), Some).buffer()
}

/// An upload buffer that may make a heap, with a claim held by the caller
/// when they are making an arena.
#[track_caller]
pub(crate) fn upload_buffer(
    device: &ID3D12Device,
    pool: crate::hostmem::Pool,
    size: u64,
    claim: Option<&UploadClaim>,
) -> Option<ID3D12Resource> {
    place(
        device, Kind::Upload, pool, size,
        D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, Growth::Inline(claim), Some,
    ).buffer()
}

/// What [`upload_buffer_existing`] found.
pub(crate) enum Existing<T> {
    /// Placed in a heap there was.
    Placed(T),
    /// No heap had the piece (or it is too large for one); none is made.
    NoRoom,
    /// The host refused the placement, its tag or its mapping.
    Failed,
}

impl<T> Existing<T> {
    fn buffer(self) -> Option<T> {
        match self {
            Self::Placed(buffer) => Some(buffer),
            Self::NoRoom | Self::Failed => None,
        }
    }
}

/// Maps upload memory from an existing heap. A failure gives the piece
/// back quietly so that the arena job's back-off is its only retry.
#[track_caller]
pub(crate) fn upload_buffer_existing<T>(
    device: &ID3D12Device,
    pool: crate::hostmem::Pool,
    size: u64,
    map: impl FnOnce(ID3D12Resource) -> Option<T>,
) -> Existing<T> {
    place(
        device, Kind::Upload, pool, size,
        D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, Growth::Existing, map,
    )
}

#[track_caller]
fn place<T>(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
    growth: Growth<'_>,
    complete: impl FnOnce(ID3D12Resource) -> Option<T>,
) -> Existing<T> {
    // The largest piece is already aligned.
    if size > MOST {
        return Existing::NoRoom;
    }
    let len = size.max(1).next_multiple_of(STEP);
    let Some((heap, number, at)) = take(device, kind, len, growth) else { return Existing::NoRoom };
    let inline = matches!(growth, Growth::Inline(_));
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        give(kind, number, at, len, inline);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = kind as usize,
                "a buffer could not be placed in a heap of ours (said once)"
            );
        });
        return Existing::Failed;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
        wake_arena: AtomicBool::new(inline),
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // The tag gives the charge back even on refusal, so count it first.
    crate::hostmem::piece(pool, kind.place(), len);
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    let tagged = unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) };
    // SAFETY: `unknown` keeps the piece alive through placement and mapping,
    // including when either fails and destroys the unpublished buffer.
    let wake_arena = unsafe { &(*piece).wake_arena };
    let result = finish_placement(buffer, tagged, wake_arena, complete);
    drop(unknown);
    drop(heap);
    if !inline && matches!(result, Existing::Placed(_)) {
        // Only a successful speculative take can ask for more capacity.
        reserve_ahead(kind, &pools()[kind as usize]);
    }
    result
}

/// The caller holds the heap and the tag until the unpublished buffer is
/// either ready or destroyed. Only a successful mapping arms its wakeup.
fn finish_placement<B, T>(
    buffer: B,
    tagged: windows::core::Result<()>,
    wake_arena: &AtomicBool,
    complete: impl FnOnce(B) -> Option<T>,
) -> Existing<T> {
    if let Err(error) = tagged {
        drop(buffer);
        COUNT[2].fetch_add(1, Ordering::Relaxed);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(%error, "a placed buffer could not hold its heap piece (said once)"));
        return Existing::Failed;
    }
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    let Some(placed) = complete(buffer) else { return Existing::Failed };
    wake_arena.store(true, Ordering::Relaxed);
    Existing::Placed(placed)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`). Counted in its pool (`crate::hostmem`) while it is
/// held, and given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        put_back(self.kind, self.number, self.at, self.len, true);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) || len > MOST {
        return None;
    }
    let (heap, number, at) = take(device, kind, len, Growth::Inline(None))?;
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, lifetime tags refused, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps = pools().iter().map(|p| p.heaps.iter().flatten().count() as u64).sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        COUNT[2].load(Ordering::Relaxed),
        heaps,
        COUNT[3].load(Ordering::Relaxed),
    ]
}
