//! Host copies of memory the GPU owns outside the title's alias pool
//! (`crate::shadow`'s owned copies), placed in heaps shared by many.
//!
//! Each such copy was a committed buffer of its own. Making one is a call
//! into the kernel, 1 to 3 ms on an RTX 5060, on the title's render thread
//! that binds the view asking for it. A frame reset made about 210 of them
//! in one frame (190 to 370 ms of the reset's stall), and the world's entry
//! 2,320 (640 ms). Placing a buffer in a heap made already takes
//! microseconds.
//!
//! A copy is placed at the next free offset of the heap made last, and a
//! range is never placed twice: a heap is zeroed when it is made, so a copy
//! starts with zeroed bytes, as a committed buffer did. When a copy does not
//! fit, a new heap is made and the last one is let go here: each placed copy
//! holds its heap (`crate::poolheap::hold`), so a heap goes with the last
//! copy in it, after the card is done with that copy. A copy larger than
//! [`LARGEST`] is committed as before, and so is one whose heap or placement
//! the host refuses, or whose heap the card's budget refuses.
//!
//! **What heaps keep.** A copy that lives on keeps its whole heap, with the
//! ranges of copies gone before it. So the bytes of the copies alive
//! (`Counts::live`) and of the heaps they keep (`Counts::kept`) are
//! counted, and a heap is made only while the heaps kept, with it, stay
//! within twice the copies alive and [`SLACK`] ([`may_grow`]). Past that a
//! copy is committed on its own until copies are let go. So the heaps
//! kept never pass twice the most bytes of copies alive at once, the slack
//! and the heap being filled; a committed buffer each kept the bytes alive.
//!
//! **`LARP_COPIES_PLACED`.** Buffer objects' copies (`Shadow::uploaded_copy`)
//! are placed here too, and no heap is made on the thread that places a copy:
//! one spare heap is made ahead by `crate::ahead`'s thread ([`make_ahead`])
//! and kept ready (the one in `Slabs::next`), so a copy that finds no room in the heap
//! placed in takes the spare and asks for its refill (urgently, with
//! `crate::ahead::want_now`) rather than making a heap on the placing thread.
//! The spare is made at the start, when it is taken up, when the heap placed
//! in is three quarters used, and by a copy that finds no room and no spare
//! (that copy is committed, as before, and the heap placed in stays for
//! smaller copies). The bound above holds for the spare too (an admission
//! test, checked before each), and only one is kept: with the heap placed in,
//! two heaps are pre-committed at most. A heap made after an owned copy's
//! miss takes no budget, as the commit it spares would take none; the others
//! (the spare's refill included) are held against the card's budget for
//! copies while they are made (`crate::cardmem::reserve`), and so is a heap
//! made inline on the placing thread. Where the budget refuses, none is made
//! and the copy falls back to committing on its own, as before, rather than
//! pass the card's cap.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESIDENCY_PRIORITY, ID3D12Device1, ID3D12Heap, ID3D12Pageable,
};

use windows::core::Interface;

/// The bytes of a heap.
const HEAP: u64 = 16 << 20;
/// The largest copy placed: one heap holds 16 of them at least.
const LARGEST: u64 = 1 << 20;
/// A buffer's placement alignment.
const ALIGN: u64 = 1 << 16;
/// What the heaps kept may hold past twice the copies alive.
const SLACK: u64 = 64 << 20;
/// With buffer-object placement on, limit the whole shared pool on a card
/// under 10 GiB. This includes a heap made ahead, even before its first copy.
const SMALL_CARD_SLAB_MAX: u64 = 256 << 20;

/// The bytes of copies placed and alive, and of the heaps that hold them
/// (with the one placed in now).
#[derive(Default)]
struct Counts {
    live: AtomicU64,
    kept: AtomicU64,
}

static COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
};

/// A heap's share of `Counts::kept`, given back when the last copy in it
/// and the heap's turn as the one placed in are over.
struct Book {
    counts: &'static Counts,
    /// Wake the worker when the current heap of a tight-budget pool empties.
    reclaim_on_retire: AtomicBool,
}

impl Book {
    fn new(counts: &'static Counts) -> Arc<Self> {
        Arc::new(Self { counts, reclaim_on_retire: AtomicBool::new(false) })
    }
}

impl Drop for Book {
    fn drop(&mut self) {
        self.counts.kept.fetch_sub(HEAP, Relaxed);
    }
}

/// A copy's place: kept with the copy, it counts the copy's bytes as alive
/// and its heap as kept until the copy is let go.
pub(crate) struct Placed {
    book: Option<Arc<Book>>,
    bytes: u64,
}

impl Drop for Placed {
    fn drop(&mut self) {
        let book = self.book.take().unwrap();
        book.counts.live.fetch_sub(self.bytes, Relaxed);
        let current = book.reclaim_on_retire.load(Acquire).then(|| Arc::downgrade(&book));
        drop(book);
        // Check after dropping our reference. If two copies retire together,
        // the last one still sees the heap's sole reference.
        if current.is_some_and(|book| book.strong_count() == 1) {
            crate::ahead::want(crate::ahead::Job::CopiesHeap);
        }
    }
}

/// Where in a heap whose next free offset is `next` a buffer of `size`
/// bytes goes (the offset, and the next free one after it); `None` if it
/// does not fit.
fn fit(next: u64, size: u64) -> Option<(u64, u64)> {
    let at = next.checked_next_multiple_of(ALIGN)?;
    let end = at.checked_add(size.checked_next_multiple_of(ALIGN)?)?;
    (end <= HEAP).then_some((at, end))
}

/// Whether one more heap may be made for a copy of `size` bytes, with
/// `live` bytes of copies alive and `kept` bytes of heaps kept.
fn may_grow(live: u64, kept: u64, size: u64) -> bool {
    kept.saturating_add(HEAP)
        <= live
            .saturating_add(size)
            .saturating_mul(2)
            .saturating_add(SLACK)
}

/// The heap placed in now, and its next free offset.
struct Now<H> {
    heap: H,
    next: u64,
    book: Arc<Book>,
}

/// The heaps copies are placed in, of `H` (a host heap; a stand-in in the
/// tests).
struct Slabs<H> {
    counts: &'static Counts,
    tight_budget: bool,
    now: Option<Now<H>>,
    /// `LARP_COPIES_PLACED`: the heap made ahead (`crate::ahead`), counted in
    /// `kept` from its install by its book.
    next: Option<(H, Arc<Book>)>,
    /// The early ask (the heap placed in three quarters used) was made for
    /// this `now`.
    early_asked: bool,
    /// A copy of each kind did not fit and nothing was ahead, since the last
    /// heap made ahead was installed.
    missed_owned: bool,
    missed_uploaded: bool,
    /// The card's room for copies, asked for a heap made inline (the tests
    /// put a refusal or no figures there).
    budget: fn() -> Budget,
}

/// Whose copy is placed: of memory the GPU owns (`Shadow::owned_copy`), or
/// of a buffer object (`Shadow::uploaded_copy`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum CopyKind {
    Owned,
    Uploaded,
}

/// Whether a placement asks for a heap made ahead, and how: an owned copy's
/// miss may skip a back-off for a refused budget (`ahead::want_now`), its heap
/// taking no budget, as the commit it spares would take none.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ask {
    No,
    Plain,
    Now,
}

/// What the card's room for copies said about a heap made inline: its bytes
/// held while it is made (committed with it), no figures to go by, or refused
/// (the copy commits on its own, as before).
enum Budget {
    Reserved(crate::cardmem::Reservation),
    Unbudgeted,
    Refused,
}

/// What a placement gave: the heap, the offset and the place to keep with
/// the copy (`None`: commit it on its own); the heap placed in before, if it
/// was let go, to drop once the lock is let go (it may be the last reference
/// to the heap, and its release waits in the driver); and the ask for a heap
/// made ahead.
struct Placing<H> {
    placed: Option<(H, u64, Placed)>,
    gone: Option<H>,
    ask: Ask,
}

impl<H: Clone> Slabs<H> {
    const EMPTY: Self = Slabs {
        counts: &COUNTS,
        tight_budget: false,
        now: None,
        next: None,
        early_asked: false,
        missed_owned: false,
        missed_uploaded: false,
        budget: inline_budget,
    };

    /// Whether a heap may be made, by the copies alive and the heaps kept.
    fn may_grow(&self) -> bool {
        let kept = self.counts.kept.load(Relaxed);
        (!self.tight_budget || kept <= SMALL_CARD_SLAB_MAX - HEAP)
            && may_grow(self.counts.live.load(Relaxed), kept, ALIGN)
    }

    /// A current heap can be let go once no placement holds its book and it
    /// is past three quarters used: only then can a copy miss it (copies are
    /// at most 1 MiB of a 16 MiB heap), so a heap barely used is kept rather
    /// than let go and made again after every short burst.
    fn reclaimable(&self) -> bool {
        self.tight_budget
            && self
                .now
                .as_ref()
                .is_some_and(|n| Arc::strong_count(&n.book) == 1 && n.next * 4 > HEAP * 3)
    }

    /// Keep the book charged until the worker drops the detached heap.
    fn take_unused(&mut self) -> Option<Now<H>> {
        if self.reclaimable() {
            self.early_asked = false;
            self.now.take()
        } else {
            None
        }
    }

    /// The early ask: once per `now`, when it is three quarters used and
    /// nothing is ahead.
    fn early_ask(&mut self) -> Ask {
        let late = self.now.as_ref().is_some_and(|n| n.next * 4 > HEAP * 3);
        if !self.early_asked && self.next.is_none() && late && self.may_grow() {
            self.early_asked = true;
            Ask::Plain
        } else {
            Ask::No
        }
    }

    /// A heap and an offset in it, never placed before, for a buffer of
    /// `size` bytes of `kind`; no placement for a copy to commit on its own.
    ///
    /// With `ahead` (`LARP_COPIES_PLACED` and its thread), no heap is made
    /// here: a copy that does not fit the heap placed in goes to the heap
    /// made ahead, or, with none, is committed and asks for one (the heap
    /// placed in stays, for smaller copies). Without, a heap is made by
    /// `make` when the last does not hold the copy, as before, held against
    /// the card's room for copies while it is made; refused there, it is not
    /// made and the copy is committed on its own.
    fn place(&mut self, size: u64, kind: CopyKind, make: impl FnOnce() -> Option<H>, ahead: bool) -> Placing<H> {
        let mut out = Placing { placed: None, gone: None, ask: Ask::No };
        if size == 0 || size > LARGEST {
            return out;
        }
        let bytes = size.next_multiple_of(ALIGN);
        let counts = self.counts;
        if let Some(n) = self.now.as_mut()
            && let Some((at, end)) = fit(n.next, bytes)
        {
            n.next = end;
            counts.live.fetch_add(bytes, Relaxed);
            let placed = Placed {
                book: Some(n.book.clone()),
                bytes,
            };
            out.placed = Some((n.heap.clone(), at, placed));
            if ahead {
                out.ask = self.early_ask();
            }
            return out;
        }
        if ahead {
            let Some((heap, book)) = self.next.take() else {
                // A miss is noted (and asks) only where a heap may be made: one noted past the
                // bound would later exempt a heap of the other kind from its gate.
                if self.may_grow() || self.reclaimable() {
                    match kind {
                        CopyKind::Owned => self.missed_owned = true,
                        CopyKind::Uploaded => self.missed_uploaded = true,
                    }
                    out.ask = if kind == CopyKind::Owned { Ask::Now } else { Ask::Plain };
                } else {
                    (self.missed_owned, self.missed_uploaded) = (false, false);
                }
                return out;
            };
            // The heap made ahead takes over; the last is let go (after the lock).
            out.gone = self.now.take().map(|n| {
                n.book.reclaim_on_retire.store(false, Release);
                n.heap
            });
            let Some((at, end)) = fit(0, bytes) else { return out };
            book.reclaim_on_retire.store(self.tight_budget, Release);
            counts.live.fetch_add(bytes, Relaxed);
            let placed = Placed {
                book: Some(book.clone()),
                bytes,
            };
            self.now = Some(Now {
                heap: heap.clone(),
                next: end,
                book,
            });
            self.early_asked = false;
            out.placed = Some((heap, at, placed));
            // The spare was taken up: ask for its refill at once (urgently),
            // so that the next copy that finds no room takes a spare instead
            // of committing on its own. Past the bound no refill is made; a
            // miss then commits, as before.
            out.ask = if self.may_grow() { Ask::Now } else { Ask::No };
            return out;
        }
        // The last heap is let go here: the copies in it hold it. Its book
        // goes now (an atomic); the heap after the lock.
        out.gone = self.now.take().map(|n| n.heap);
        if !may_grow(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes) {
            return out;
        }
        // The card's room for copies is asked for the heap's bytes, as for a
        // heap made ahead: refused, none is made and the copy commits on its
        // own, as on the bound's refusal.
        let held = match (self.budget)() {
            Budget::Reserved(r) => Some(r),
            Budget::Unbudgeted => None,
            Budget::Refused => {
                crate::ahead::count(if REFUSING.swap(true, Relaxed) {
                    crate::ahead::counter::COPY_REFUSED_RETRIES
                } else {
                    crate::ahead::counter::COPY_REFUSED
                });
                return out;
            }
        };
        let Some(heap) = make() else { return out };
        // (`held` is given back if the heap is made and not placed.)
        let Some((at, end)) = fit(0, bytes) else { return out };
        counts.kept.fetch_add(HEAP, Relaxed);
        let book = Book::new(counts);
        counts.live.fetch_add(bytes, Relaxed);
        if let Some(r) = held {
            r.commit();
        }
        REFUSING.store(false, Relaxed);
        let placed = Placed {
            book: Some(book.clone()),
            bytes,
        };
        self.now = Some(Now {
            heap: heap.clone(),
            next: end,
            book,
        });
        out.placed = Some((heap, at, placed));
        out
    }
}

/// Asks the card's room for copies for a heap made inline, as `make_ahead`
/// asks for one made ahead. Without figures nothing is known or held: the
/// heap is made as before.
fn inline_budget() -> Budget {
    match crate::cardmem::reserve(HEAP) {
        crate::cardmem::Reserve::Granted(r) => Budget::Reserved(r),
        crate::cardmem::Reserve::NoFigures => Budget::Unbudgeted,
        crate::cardmem::Reserve::Refused => Budget::Refused,
    }
}

static SLABS: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs::EMPTY);

fn slabs() -> std::sync::MutexGuard<'static, Slabs<ID3D12Heap>> {
    SLABS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A heap and an offset in it, never placed before, for a buffer of
/// `size` bytes of `kind`, and the place to keep with the copy; `None` for a
/// copy to commit on its own.
pub(crate) fn place(size: u64, kind: CopyKind) -> Option<(ID3D12Heap, u64, Placed)> {
    let ahead = crate::perf_flags::copies_placed() && crate::ahead::running();
    let p = slabs().place(size, kind, make_inline, ahead);
    // After the lock: asking takes no lock, and the heap let go may be
    // released here.
    match p.ask {
        Ask::Now => {
            crate::ahead::want_now(crate::ahead::Job::CopiesHeap);
        }
        Ask::Plain => {
            crate::ahead::want(crate::ahead::Job::CopiesHeap);
        }
        Ask::No => {}
    }
    drop(p.gone);
    p.placed
}

/// Why a heap is made ahead, and so whether it is held against the card's
/// budget: a heap after an owned copy's miss is not (a committed copy would
/// take the same bytes with no budget check); the others are, whole, while
/// being made.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Reason {
    OwnedMiss,
    UploadedMiss,
    Prewarm,
    Early,
    /// The spare was taken up and none is ready: make the next one.
    Spare,
}

impl<H: Clone> Slabs<H> {
    /// Why a heap is to be made ahead now, if one is: none while one is
    /// ahead; none past the bound of the heaps kept (the miss flags then
    /// cleared: no miss is left to exempt a heap later); none for an ask
    /// already answered (a heap installed and taken up since, the heap placed
    /// in not yet three quarters used). Otherwise the one spare is kept
    /// filled: the heap placed in not yet three quarters used still asks for
    /// its refill as `Spare`.
    fn wanted(&mut self) -> Option<Reason> {
        if self.next.is_some() {
            return None;
        }
        if !self.may_grow() {
            (self.missed_owned, self.missed_uploaded) = (false, false);
            return None;
        }
        match &self.now {
            _ if self.missed_owned => Some(Reason::OwnedMiss),
            _ if self.missed_uploaded => Some(Reason::UploadedMiss),
            None => Some(Reason::Prewarm),
            Some(n) if n.next * 4 > HEAP * 3 => Some(Reason::Early),
            Some(_) => Some(Reason::Spare),
        }
    }
}

impl Reason {
    fn counter(self) -> usize {
        use crate::ahead::counter::*;
        match self {
            Reason::OwnedMiss => COPY_HEAP_OWNED_MISS,
            Reason::UploadedMiss => COPY_HEAP_UPLOADED_MISS,
            Reason::Prewarm => COPY_HEAP_PREWARM,
            Reason::Early => COPY_HEAP_EARLY,
            Reason::Spare => COPY_HEAP_SPARE,
        }
    }
}

/// Set while the budget refuses a heap for copies, made ahead or inline, so
/// that a refusal is counted once (its retries apart).
static REFUSING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `crate::ahead`'s job: the next heap for copies, made ahead and installed
/// as `next` (the one spare), if one is still wanted and may be made.
///
/// After a buffer object's copy missed, early, at the start, and when the
/// spare was taken up, a heap is held against the card's budget while it is
/// made (`crate::cardmem::reserve`); a refusal waits after a miss and early
/// on, but at the start and for the spare's refill the ask is let go (the
/// next take or miss asks again, urgently), so a refused refill commits as
/// before rather than pass the cap. After an owned copy's miss, only the
/// bound of the heaps kept applies, as before.
pub(crate) fn make_ahead() -> crate::ahead::Step {
    use crate::ahead::Step;
    use crate::cardmem::Reserve;
    let tight_budget = crate::cardmem::tight_copy_budget();
    let unused = {
        let mut slabs = slabs();
        slabs.tight_budget = tight_budget;
        if let Some(now) = &slabs.now {
            now.book.reclaim_on_retire.store(tight_budget, Release);
        }
        slabs.take_unused()
    };
    // `Now` drops the heap before its book, outside `SLABS`. Check the
    // allowance only after the book stops counting the old heap.
    drop(unused);
    let Some(reason) = slabs().wanted() else { return Step::Done };
    let reservation = if reason == Reason::OwnedMiss {
        None
    } else {
        // A refusal waits (the ask kept) after a miss and early on (`wanted` says early only
        // while the heap placed in is past three quarters, so the retries end with an install, a
        // miss or the bound); at the start and for the spare's refill it is let go, the next take
        // or miss asking again. Without figures nothing is waited for: the copies are committed
        // as before, and the next miss asks again.
        let wait = if matches!(reason, Reason::Prewarm | Reason::Spare) { Step::Done } else { Step::Later };
        match crate::cardmem::reserve(HEAP) {
            Reserve::Granted(r) => Some(r),
            Reserve::NoFigures => {
                crate::ahead::count(crate::ahead::counter::COPY_NO_FIGURES);
                return Step::Done;
            }
            Reserve::Refused => {
                crate::ahead::count(if REFUSING.swap(true, Relaxed) {
                    crate::ahead::counter::COPY_REFUSED_RETRIES
                } else {
                    crate::ahead::counter::COPY_REFUSED
                });
                return wait;
            }
        }
    };
    // (`reservation` is given back if this returns or unwinds before the commit.)
    let Some(heap) = make() else { return Step::Failed };
    let surplus = {
        let mut s = slabs();
        if s.next.is_some() {
            Some(heap)
        } else {
            COUNTS.kept.fetch_add(HEAP, Relaxed);
            s.next = Some((heap, Book::new(&COUNTS)));
            (s.missed_owned, s.missed_uploaded) = (false, false);
            None
        }
    };
    match surplus {
        None => {
            if let Some(r) = reservation {
                r.commit();
            }
            REFUSING.store(false, Relaxed);
            crate::ahead::count(reason.counter());
        }
        Some(heap) => {
            drop(reservation);
            drop(heap);
            crate::ahead::count(crate::ahead::counter::COPY_HEAP_SURPLUS);
        }
    }
    Step::Done
}

/// [`make`] on the placing thread (without `LARP_COPIES_PLACED`), counted.
fn make_inline() -> Option<ID3D12Heap> {
    crate::ahead::count(crate::ahead::counter::COPY_HEAP_INLINE);
    make()
}

fn make() -> Option<ID3D12Heap> {
    let host = crate::host::host_if_initialized()?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: HEAP,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(error = ?made.err(), "host copies: no heap to place them in: each is made on its own (said once)")
        });
        return None;
    };
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    if crate::perf_flags::copies_placed()
        && crate::ahead::running()
        && let (Ok(device), Ok(pageable)) = (host.device.cast::<ID3D12Device1>(), heap.cast::<ID3D12Pageable>())
    {
        // The priority used by larpcity's UAV copies, between NORMAL and HIGH.
        let objects = [Some(pageable)];
        let priorities = [D3D12_RESIDENCY_PRIORITY(0x9000_0000_u32 as i32)];
        // SAFETY: both pointers name live one-element arrays.
        if let Err(error) = unsafe { device.SetResidencyPriority(1, objects.as_ptr(), priorities.as_ptr()) } {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::debug!(%error, "host copies: no elevated residency priority for copy heaps (said once)"));
        }
    }
    crate::host::name(&heap, || "host copies of title memory".to_owned());
    tracing::debug!(
        live_mb = COUNTS.live.load(Relaxed) >> 20,
        kept_mb = (COUNTS.kept.load(Relaxed) + HEAP) >> 20,
        "host copies: a heap made for copies of title memory"
    );
    Some(heap)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts() -> &'static Counts {
        Box::leak(Box::default())
    }

    #[test]
    fn copies_are_placed_one_after_another_on_64_kib() {
        assert_eq!(fit(0, 1), Some((0, ALIGN)));
        assert_eq!(fit(ALIGN, 3 * ALIGN), Some((ALIGN, 4 * ALIGN)));
        assert_eq!(fit(ALIGN + 1, ALIGN), Some((2 * ALIGN, 3 * ALIGN)));
    }

    #[test]
    fn a_copy_that_does_not_fit_asks_for_a_new_heap() {
        assert_eq!(fit(HEAP - ALIGN, ALIGN), Some((HEAP - ALIGN, HEAP)));
        assert_eq!(fit(HEAP - ALIGN, ALIGN + 1), None);
        assert_eq!(fit(HEAP, 1), None);
        assert_eq!(fit(u64::MAX - 1, ALIGN), None);
    }

    #[test]
    fn the_largest_copy_fits_a_fresh_heap_many_times() {
        const { assert!(LARGEST <= HEAP / 16) };
        assert_eq!(fit(0, LARGEST), Some((0, LARGEST)));
    }

    #[test]
    fn copies_and_heaps_are_counted_until_let_go() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, ..Slabs::EMPTY };
        let a = slabs.place(1, CopyKind::Owned, || Some(1), false).placed.unwrap();
        let b = slabs.place(ALIGN + 1, CopyKind::Owned, || unreachable!(), false).placed.unwrap();
        assert_eq!((a.0, a.1, b.0, b.1), (1, 0, 1, ALIGN));
        assert_eq!(
            (c.live.load(Relaxed), c.kept.load(Relaxed)),
            (3 * ALIGN, HEAP)
        );
        assert!(slabs.place(LARGEST + 1, CopyKind::Owned, || unreachable!(), false).placed.is_none());
        drop((a, b));
        assert_eq!(c.live.load(Relaxed), 0);
        // The heap placed in now is still kept.
        assert_eq!(c.kept.load(Relaxed), HEAP);
        slabs.now = None;
        assert_eq!(c.kept.load(Relaxed), 0);
    }

    /// Installs a heap made ahead, as `make_ahead` does.
    fn install(slabs: &mut Slabs<u32>, heap: u32) {
        slabs.counts.kept.fetch_add(HEAP, Relaxed);
        slabs.next = Some((heap, Book::new(slabs.counts)));
        (slabs.missed_owned, slabs.missed_uploaded) = (false, false);
    }

    /// Ahead, no heap is made by a placement: a miss with nothing ahead is committed, asks (an
    /// owned copy's urgently), and keeps the heap placed in for smaller copies.
    #[test]
    fn ahead_a_miss_commits_and_asks() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, ..Slabs::EMPTY };
        let first = slabs.place(1, CopyKind::Uploaded, || unreachable!(), true);
        assert!(first.placed.is_none());
        assert_eq!(first.ask, Ask::Plain);
        assert!(slabs.missed_uploaded && !slabs.missed_owned);
        let owned = slabs.place(1, CopyKind::Owned, || unreachable!(), true);
        assert_eq!(owned.ask, Ask::Now);
        assert!(slabs.missed_owned);
        // A heap is installed; the next copy takes it, and the flags were cleared.
        install(&mut slabs, 7);
        let p = slabs.place(LARGEST, CopyKind::Uploaded, || unreachable!(), true);
        assert_eq!(p.placed.as_ref().map(|p| (p.0, p.1)), Some((7, 0)));
        assert!(p.gone.is_none());
        assert!(!slabs.missed_owned && !slabs.missed_uploaded);
        // Fill most of it: a large copy misses, and a small one still fits the heap kept.
        let mut alive = vec![p.placed.unwrap().2];
        for _ in 0..14 {
            alive.push(slabs.place(LARGEST, CopyKind::Uploaded, || unreachable!(), true).placed.unwrap().2);
        }
        // 64 KiB left.
        alive.push(slabs.place(LARGEST - ALIGN, CopyKind::Uploaded, || unreachable!(), true).placed.unwrap().2);
        let miss = slabs.place(LARGEST, CopyKind::Uploaded, || unreachable!(), true);
        assert!(miss.placed.is_none());
        let small = slabs.place(ALIGN, CopyKind::Uploaded, || unreachable!(), true);
        assert_eq!(small.placed.as_ref().map(|p| p.0), Some(7));
    }

    #[test]
    fn a_small_card_caps_shared_slabs_including_the_spare() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, tight_budget: true, ..Slabs::EMPTY };
        let mut held = Vec::new();
        let heaps = (SMALL_CARD_SLAB_MAX / HEAP) as u32;
        for heap in 0..heaps {
            assert!(slabs.wanted().is_some());
            install(&mut slabs, heap);
            if heap + 1 == heaps {
                assert_eq!(c.kept.load(Relaxed), SMALL_CARD_SLAB_MAX);
                assert!(!slabs.may_grow());
            }
            for copy in 0..HEAP / LARGEST {
                let last = heap + 1 == heaps && copy + 1 == HEAP / LARGEST;
                let size = if last { LARGEST - ALIGN } else { LARGEST };
                let p = slabs.place(size, CopyKind::Uploaded, || unreachable!(), true);
                held.push(p.placed.unwrap().2);
            }
        }
        assert_eq!(slabs.now.as_ref().unwrap().next, HEAP - ALIGN);
        assert!(slabs.now.as_ref().unwrap().book.reclaim_on_retire.load(Relaxed));
        for kind in [CopyKind::Uploaded, CopyKind::Owned] {
            let miss = slabs.place(LARGEST, kind, || unreachable!(), true);
            assert!(miss.placed.is_none());
            assert_eq!(miss.ask, Ask::No);
        }
        assert_eq!(slabs.wanted(), None);
        assert!(may_grow(c.live.load(Relaxed), c.kept.load(Relaxed), ALIGN));
        // Large cards go by the existing growth bound alone.
        slabs.tight_budget = false;
        assert!(slabs.wanted().is_some());
        slabs.tight_budget = true;
        // All older slabs stay pinned. The current one cannot go while
        // its last placement still holds it.
        let last = held.pop().unwrap();
        held.truncate(held.len() - (HEAP / LARGEST - 1) as usize);
        assert_eq!(held.len() as u64 * LARGEST, SMALL_CARD_SLAB_MAX - HEAP);
        assert!(slabs.take_unused().is_none());
        drop(last);
        assert_eq!(c.kept.load(Relaxed), SMALL_CARD_SLAB_MAX);
        let miss = slabs.place(LARGEST, CopyKind::Owned, || unreachable!(), true);
        assert_eq!(miss.ask, Ask::Now);
        let unused = slabs.take_unused().unwrap();
        assert_eq!(unused.heap, heaps - 1);
        assert!(slabs.now.is_none());
        assert!(!slabs.may_grow());
        drop(unused);
        assert_eq!(c.kept.load(Relaxed), SMALL_CARD_SLAB_MAX - HEAP);
        assert_eq!(slabs.wanted(), Some(Reason::OwnedMiss));
        install(&mut slabs, heaps);
        let replacement = slabs.place(LARGEST, CopyKind::Owned, || unreachable!(), true).placed.unwrap();
        assert_eq!((replacement.0, replacement.1), (heaps, 0));
        assert_eq!(c.kept.load(Relaxed), SMALL_CARD_SLAB_MAX);
    }

    /// A small card keeps a barely used heap once its copies are let go: a
    /// short burst does not let it go and make another (no churn); past three
    /// quarters, where a copy can miss it, it may go.
    #[test]
    fn a_small_card_keeps_a_barely_used_heap() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, tight_budget: true, ..Slabs::EMPTY };
        install(&mut slabs, 1);
        let one = slabs.place(ALIGN, CopyKind::Uploaded, || unreachable!(), true).placed.unwrap();
        drop(one.2);
        assert!(slabs.take_unused().is_none());
        assert_eq!(slabs.now.as_ref().map(|n| n.heap), Some(1));
        // Fill past three quarters, then let every copy go: now it may be let go.
        let mut held = Vec::new();
        while slabs.now.as_ref().unwrap().next * 4 <= HEAP * 3 {
            held.push(slabs.place(LARGEST, CopyKind::Uploaded, || unreachable!(), true).placed.unwrap().2);
        }
        drop(held);
        assert_eq!(slabs.take_unused().map(|n| n.heap), Some(1));
    }

    /// The early ask is made once per heap placed in, three quarters on, and again for the next.
    #[test]
    fn ahead_the_early_ask_is_once_per_heap() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, ..Slabs::EMPTY };
        install(&mut slabs, 1);
        let mut asks = 0;
        let mut alive = Vec::new();
        for _ in 0..16 {
            let p = slabs.place(LARGEST, CopyKind::Uploaded, || unreachable!(), true);
            asks += (p.ask == Ask::Plain) as u32;
            alive.push(p.placed.unwrap().2);
        }
        assert_eq!(asks, 1);
        // The next heap: its first copy displaces heap 1 (handed back) and the ask is armed again.
        install(&mut slabs, 2);
        let p = slabs.place(LARGEST, CopyKind::Uploaded, || unreachable!(), true);
        assert_eq!(p.gone, Some(1));
        assert!(!slabs.early_asked);
    }

    /// A miss after a refused or failed refill asks again: no latch stops it.
    #[test]
    fn ahead_a_miss_asks_again_after_a_refusal() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, ..Slabs::EMPTY };
        assert_eq!(slabs.place(1, CopyKind::Uploaded, || unreachable!(), true).ask, Ask::Plain);
        // (The worker was refused: nothing installed.)
        assert_eq!(slabs.place(1, CopyKind::Uploaded, || unreachable!(), true).ask, Ask::Plain);
        // Past the bound of the heaps kept, nothing is asked.
        c.kept.store(4 * HEAP + SLACK, Relaxed);
        assert_eq!(slabs.place(1, CopyKind::Uploaded, || unreachable!(), true).ask, Ask::No);
        c.kept.store(0, Relaxed);
    }

    /// Which reason a heap is made for, if one is.
    #[test]
    fn the_reason_of_a_heap() {
        let mut slabs = Slabs::<u32> { counts: counts(), ..Slabs::EMPTY };
        assert_eq!(slabs.wanted(), Some(Reason::Prewarm));
        slabs.missed_uploaded = true;
        assert_eq!(slabs.wanted(), Some(Reason::UploadedMiss));
        slabs.missed_owned = true;
        assert_eq!(slabs.wanted(), Some(Reason::OwnedMiss));
        (slabs.missed_owned, slabs.missed_uploaded) = (false, false);
        // One ahead: none.
        install(&mut slabs, 1);
        assert_eq!(slabs.wanted(), None);
        // Taken up: an ask queued meanwhile finds the heap barely used, and asks for the spare's refill.
        let mut alive = vec![slabs.place(ALIGN, CopyKind::Owned, || unreachable!(), true).placed.unwrap().2];
        assert_eq!(slabs.wanted(), Some(Reason::Spare));
        // Three quarters on: early.
        while slabs.now.as_ref().is_some_and(|n| n.next * 4 <= HEAP * 3) {
            alive.push(slabs.place(LARGEST, CopyKind::Owned, || unreachable!(), true).placed.unwrap().2);
        }
        assert_eq!(slabs.wanted(), Some(Reason::Early));
    }

    /// The spare is taken up by a copy that finds no room (no heap is made on
    /// the placing thread), and its refill is asked for urgently. Past the
    /// bound of the heaps kept nothing is made, and a later miss asks nothing:
    /// it commits, as the inline path did, rather than pass the cap. (The
    /// card's own refusal, `crate::cardmem::reserve`, is not reachable from
    /// here: `wanted` is the pure admission test in front of it.)
    #[test]
    fn taking_the_spare_asks_for_its_refill_but_not_past_the_bound() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, ..Slabs::EMPTY };
        install(&mut slabs, 1);
        assert_eq!(slabs.wanted(), None);
        let mut alive = Vec::new();
        let taken = slabs.place(LARGEST, CopyKind::Owned, || unreachable!(), true);
        assert_eq!(taken.placed.as_ref().map(|p| (p.0, p.1)), Some((1, 0)));
        assert_eq!(taken.ask, Ask::Now);
        assert_eq!(slabs.wanted(), Some(Reason::Spare));
        alive.push(taken.placed.unwrap().2);
        // Fill the heap taken up, so that the next copy misses it.
        while slabs.now.as_ref().is_some_and(|n| fit(n.next, LARGEST).is_some()) {
            alive.push(slabs.place(LARGEST, CopyKind::Owned, || unreachable!(), true).placed.unwrap().2);
        }
        // Past the bound no refill is made and the miss asks nothing.
        c.kept.store(4 * HEAP + SLACK, Relaxed);
        assert_eq!(slabs.wanted(), None);
        let miss = slabs.place(LARGEST, CopyKind::Owned, || unreachable!(), true);
        assert!(miss.placed.is_none());
        assert_eq!(miss.ask, Ask::No);
        // The book this test keeps is put back for the leak.
        c.kept.store(HEAP, Relaxed);
    }

    /// A miss past the bound of the heaps kept notes nothing: a later miss of the other kind gets
    /// its own reason (and gate), not the first one's.
    #[test]
    fn a_miss_past_the_bound_leaves_no_stale_reason() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, ..Slabs::EMPTY };
        c.kept.store(4 * HEAP + SLACK, Relaxed);
        let owned = slabs.place(1, CopyKind::Owned, || unreachable!(), true);
        assert_eq!(owned.ask, Ask::No);
        assert!(!slabs.missed_owned);
        c.kept.store(0, Relaxed);
        let uploaded = slabs.place(1, CopyKind::Uploaded, || unreachable!(), true);
        assert_eq!(uploaded.ask, Ask::Plain);
        assert_eq!(slabs.wanted(), Some(Reason::UploadedMiss));
        // And the worker, finding the bound reached, clears the misses noted.
        slabs.missed_owned = true;
        c.kept.store(4 * HEAP + SLACK, Relaxed);
        assert_eq!(slabs.wanted(), None);
        assert!(!slabs.missed_owned && !slabs.missed_uploaded);
        c.kept.store(0, Relaxed);
    }

    /// The heap let go for a new one comes back to the caller (to be
    /// dropped after the lock), also when no new heap may be made; its
    /// share of the heaps kept goes at once.
    #[test]
    fn the_heap_let_go_is_handed_back() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, ..Slabs::EMPTY };
        let first = slabs.place(LARGEST, CopyKind::Owned, || Some(1), false);
        assert!(first.gone.is_none());
        let (_, _, keep) = first.placed.unwrap();
        // Fill heap 1, then one more: heap 2 is made and heap 1 handed back.
        let mut alive = vec![keep];
        while slabs.now.as_ref().is_some_and(|n| fit(n.next, LARGEST).is_some()) {
            alive.push(slabs.place(LARGEST, CopyKind::Owned, || unreachable!(), false).placed.unwrap().2);
        }
        let second = slabs.place(LARGEST, CopyKind::Owned, || Some(2), false);
        assert_eq!(second.gone, Some(1));
        assert_eq!(second.placed.as_ref().map(|p| (p.0, p.1)), Some((2, 0)));
        drop(alive);
        drop(second);
        // No new heap may be made (nothing alive, the bound reached): the
        // heap let go still comes back.
        c.kept.store(4 * HEAP + SLACK, Relaxed);
        while slabs.now.as_ref().is_some_and(|n| fit(n.next, LARGEST).is_some()) {
            drop(slabs.place(LARGEST, CopyKind::Owned, || unreachable!(), false));
        }
        let refused = slabs.place(LARGEST, CopyKind::Owned, || unreachable!(), false);
        assert!(refused.placed.is_none());
        assert_eq!(refused.gone, Some(2));
    }

    /// A heap made inline is asked for against the card's room for copies: a
    /// refusal makes no heap, counts nothing and commits the copy as before;
    /// with no figures the heap is made, as the ahead path keeps its own
    /// budgetless path.
    #[test]
    fn a_refused_budget_makes_no_heap_inline() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, budget: || Budget::Refused, ..Slabs::EMPTY };
        let refused = slabs.place(LARGEST, CopyKind::Owned, || unreachable!(), false);
        assert!(refused.placed.is_none());
        assert!(refused.gone.is_none());
        assert_eq!(refused.ask, Ask::No);
        assert!(slabs.now.is_none());
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (0, 0));
        // No figures: the heap is made and counted, as before the reservation.
        slabs.budget = || Budget::Unbudgeted;
        let made = slabs.place(LARGEST, CopyKind::Owned, || Some(1), false);
        assert_eq!(made.placed.as_ref().map(|p| (p.0, p.1)), Some((1, 0)));
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (LARGEST, HEAP));
        // Fill the heap placed in, so that the next copy would need a new one.
        let mut alive = vec![made.placed.unwrap().2];
        while slabs.now.as_ref().is_some_and(|n| fit(n.next, LARGEST).is_some()) {
            alive.push(slabs.place(LARGEST, CopyKind::Owned, || unreachable!(), false).placed.unwrap().2);
        }
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (HEAP, HEAP));
        // Refused with a heap placed in: it is handed back and charged out
        // with its last copy, as on the bound's refusal.
        slabs.budget = || Budget::Refused;
        let refused = slabs.place(LARGEST, CopyKind::Owned, || unreachable!(), false);
        assert!(refused.placed.is_none());
        assert_eq!(refused.gone, Some(1));
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (HEAP, HEAP));
        drop(refused);
        drop(alive);
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (0, 0));
    }

    /// Places 200,000 copies of 64 KiB, the `n`th let go `life(n)` copies
    /// later (never for `None`), and checks after each that the heaps kept
    /// stay within twice the most copies alive so far, the slack and the
    /// heap being filled. Returns the copies placed, those left to commit,
    /// and the bytes of copies alive and of heaps kept at the end. With
    /// `ahead`, no heap is made by a placement; an ask is answered at once,
    /// as the thread of memory made ahead would, where `wanted` says so.
    fn churn(life: impl Fn(u32) -> Option<u32>, ahead: bool) -> (u32, u32, u64, u64) {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, ..Slabs::EMPTY };
        let mut alive: std::collections::BTreeMap<u32, Vec<Placed>> = Default::default();
        let mut forever = Vec::new();
        let (mut placed, mut committed, mut most) = (0, 0, 0);
        for n in 0..200_000u32 {
            alive.remove(&n);
            let p = slabs.place(ALIGN, CopyKind::Owned, || Some(n), ahead);
            if p.ask != Ask::No && slabs.wanted().is_some() {
                install(&mut slabs, n);
            }
            match p.placed {
                Some((_, _, p)) => {
                    placed += 1;
                    match life(n) {
                        Some(l) => alive.entry(n + l.max(1)).or_default().push(p),
                        None => forever.push(p),
                    }
                }
                None => committed += 1,
            }
            let (live, kept) = (c.live.load(Relaxed), c.kept.load(Relaxed));
            most = most.max(live);
            assert!(
                kept <= 2 * most + SLACK + HEAP,
                "kept {kept} most alive {most} at {n}"
            );
        }
        (
            placed,
            committed,
            c.live.load(Relaxed),
            c.kept.load(Relaxed),
        )
    }

    /// Copies let go after a few hundred others, as a frame's are: all are
    /// placed.
    #[test]
    fn short_lived_copies_are_all_placed() {
        let (placed, committed, _, kept) = churn(|n| Some(200 + n % 300), false);
        assert_eq!((placed, committed), (200_000, 0));
        // The copies of about two heaps alive at the end.
        assert!(kept <= 3 * HEAP, "kept {kept}");
        // Ahead: only the first copy (no heap yet) is committed; the heap ahead
        // is counted too, so up to one more is kept.
        let (placed, committed, _, kept) = churn(|n| Some(200 + n % 300), true);
        assert_eq!((placed, committed), (199_999, 1));
        assert!(kept <= 4 * HEAP, "kept {kept}");
    }

    /// Lifetimes from one copy to about 100,000, spread: the heaps kept stay
    /// within the bound, and every copy is placed or committed.
    #[test]
    fn staggered_lifetimes_stay_within_the_bound() {
        for ahead in [false, true] {
            let (placed, committed, _, _) = churn(|n| Some(n.wrapping_mul(2_654_435_761) % 100_000), ahead);
            assert_eq!(placed + committed, 200_000);
        }
    }

    /// One copy in seven kept for good pins every heap: past the bound the
    /// rest are committed on their own, and the heaps kept stay within it.
    #[test]
    fn copies_kept_for_good_fall_back_to_their_own_buffers() {
        for ahead in [false, true] {
            let (placed, committed, _, _) = churn(|n| (n % 7 != 0).then_some(300), ahead);
            assert!(
                placed > 0 && committed > 0,
                "placed {placed} committed {committed} ahead {ahead}"
            );
        }
    }
}
