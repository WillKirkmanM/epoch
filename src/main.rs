use std::alloc::Layout;
use std::cell::RefCell;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

// A closure that will free the memory once it's safe.
type DeferFunc = Box<dyn FnOnce() + Send>;

/// Global state tracking the current epoch and all thread activities.
struct GlobalReclaimer {
    epoch: AtomicUsize,
    threads: Mutex<Vec<Arc<ThreadState>>>,
    global_garbage: Mutex<Vec<(usize, DeferFunc)>>, // Catches garbage from exited threads
}

struct ThreadState {
    active: AtomicBool,
    epoch: AtomicUsize,
}

impl GlobalReclaimer {
    const fn new() -> Self {
        Self {
            epoch: AtomicUsize::new(0),
            threads: Mutex::new(Vec::new()),
            global_garbage: Mutex::new(Vec::new()),
        }
    }

    fn register(&self) -> Arc<ThreadState> {
        let state = Arc::new(ThreadState {
            active: AtomicBool::new(false),
            epoch: AtomicUsize::new(0),
        });
        self.threads.lock().unwrap().push(state.clone());
        state
    }

    /// Cleans up any remaining garbage at the end of the program.
    fn force_sweep(&self) {
        let mut global = self.global_garbage.lock().unwrap();
        for (_, func) in global.drain(..) {
            func();
        }
    }
}

static RECLAIMER: GlobalReclaimer = GlobalReclaimer::new();

/// Thread-local storage for keeping track of local garbage and state.
struct LocalGarbage {
    queue: Vec<(usize, DeferFunc)>,
}

// If a thread exits, we must transfer its local garbage to the global pool.
impl Drop for LocalGarbage {
    fn drop(&mut self) {
        let mut global = RECLAIMER.global_garbage.lock().unwrap();
        for item in self.queue.drain(..) {
            global.push(item);
        }
    }
}

thread_local! {
    static THREAD_STATE: Arc<ThreadState> = RECLAIMER.register();
    static LOCAL_GARBAGE: RefCell<LocalGarbage> = RefCell::new(LocalGarbage { queue: Vec::new() });
}

/// An RAII guard that marks a thread as "active" in the current epoch.
struct EpochGuard {
    state: Arc<ThreadState>,
}

impl EpochGuard {
    /// Defers the execution of a closure (usually memory deallocation) until no active 
    /// thread can possibly see the data that was unlinked in this epoch.
    fn defer<F: FnOnce() + Send + 'static>(&self, f: F) {
        let current_epoch = self.state.epoch.load(Ordering::Relaxed);
        
        let should_collect = LOCAL_GARBAGE.with(|g| {
            let mut local = g.borrow_mut();
            local.queue.push((current_epoch, Box::new(f)));
            local.queue.len() >= 16 // Trigger GC periodically
        });

        if should_collect {
            garbage_collect();
        }
    }
}

impl Drop for EpochGuard {
    fn drop(&mut self) {
        self.state.active.store(false, Ordering::SeqCst);
    }
}

/// Pins the current thread, preventing the global epoch from advancing wildly 
/// while this thread is reading shared lock-free data.
fn pin() -> EpochGuard {
    THREAD_STATE.with(|state| {
        let global_epoch = RECLAIMER.epoch.load(Ordering::SeqCst);
        state.epoch.store(global_epoch, Ordering::SeqCst);
        state.active.store(true, Ordering::SeqCst);
        EpochGuard {
            state: state.clone(),
        }
    })
}

/// The core garbage collection algorithm.
fn garbage_collect() {
    let current_global = RECLAIMER.epoch.load(Ordering::SeqCst);
    let mut min_active = current_global;

    // 1. Find the oldest epoch currently observed by any active thread.
    let threads = RECLAIMER.threads.lock().unwrap();
    for t in threads.iter() {
        if t.active.load(Ordering::SeqCst) {
            let e = t.epoch.load(Ordering::SeqCst);
            if e < min_active {
                min_active = e;
            }
        }
    }
    drop(threads);

    // 2. If all threads have caught up to the current epoch, advance it.
    if min_active == current_global {
        RECLAIMER.epoch.fetch_add(1, Ordering::SeqCst);
    }

    LOCAL_GARBAGE.with(|g| {
        let mut local = g.borrow_mut();
        
        // Pick up orphaned garbage from dead threads
        let mut global_q = RECLAIMER.global_garbage.lock().unwrap();
        if !global_q.is_empty() {
            local.queue.append(&mut global_q);
        }
        drop(global_q);

        // 3. Reclaim memory. A node unlinked at `defer_epoch` is safe to free IF
        // no active thread is still looking at that old epoch.
        let mut i = 0;
        while i < local.queue.len() {
            let defer_epoch = local.queue[i].0;
            
            if current_global >= defer_epoch + 2 && min_active > defer_epoch {
                let item = local.queue.remove(i);
                (item.1)(); // Execute the deferred closure to free memory!
            } else {
                i += 1;
            }
        }
    });
}


// A counter just to prove our GC is working in the final print statement.
static FREED_COUNT: AtomicUsize = AtomicUsize::new(0);

struct Node<T> {
    data: T,
    next: *mut Node<T>,
}

pub struct Stack<T> {
    head: AtomicPtr<Node<T>>,
}

impl<T> Stack<T> {
    pub fn new() -> Self {
        Self { head: AtomicPtr::new(ptr::null_mut()) }
    }

    pub fn push(&self, data: T) {
        let new_node = Box::into_raw(Box::new(Node {
            data,
            next: ptr::null_mut(),
        }));

        let _guard = pin();
        loop {
            let head = self.head.load(Ordering::Acquire);
            unsafe { (*new_node).next = head };
            
            if self.head.compare_exchange_weak(head, new_node, Ordering::Release, Ordering::Relaxed).is_ok() {
                break;
            }
        }
    }

    pub fn pop(&self) -> Option<T> {
        let guard = pin();
        loop {
            let head = self.head.load(Ordering::Acquire);
            if head.is_null() {
                return None;
            }

            // SAFETY: Because we are pinned, we know no other thread will free `head`
            // out from under us while we are looking at it.
            let next = unsafe { (*head).next };

            if self.head.compare_exchange_weak(head, next, Ordering::Release, Ordering::Relaxed).is_ok() {
                // Success! We unlinked the head. We extract the data by taking ownership.
                let data = unsafe { ptr::read(&(*head).data) };
                
                // We cast to usize to satisfy Send bounds for the closure.
                let head_addr = head as usize;
                
                // Defer the physical deallocation of the node until it is safe.
                guard.defer(move || {
                    let head_ptr = head_addr as *mut Node<T>;
                    unsafe {
                        // Deallocate the struct memory WITHOUT calling drop on `data`, 
                        // because we already moved `data` out above.
                        let layout = Layout::new::<Node<T>>();
                        std::alloc::dealloc(head_ptr as *mut u8, layout);
                    }
                    FREED_COUNT.fetch_add(1, Ordering::Relaxed);
                });

                return Some(data);
            }
        }
    }
}

// Clear any remaining elements when the stack is dropped
impl<T> Drop for Stack<T> {
    fn drop(&mut self) {
        while self.pop().is_some() {}
    }
}

fn main() {
    println!("Starting Lock-Free Stack test with Epoch Reclamation...");
    let stack = Arc::new(Stack::new());
    let mut handles = vec![];

    // Spawn 4 threads continuously pushing and popping concurrently
    for _ in 0..4 {
        let s = stack.clone();
        handles.push(thread::spawn(move || {
            for i in 0..100_000 {
                s.push(i);
                s.pop();
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    println!("Threads completed.");
    println!("Nodes freed concurrently during execution: {}", FREED_COUNT.load(Ordering::Relaxed));
    
    // Process anything left in the garbage queues from when the last threads exited
    RECLAIMER.force_sweep();
    
    println!("Total nodes freed after final sweep: {}", FREED_COUNT.load(Ordering::Relaxed));
    println!("Expected total: 400000");
}
