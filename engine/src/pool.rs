//! Tiny persistent thread pool: `run(|t| ...)` calls the closure once per thread index (0..n) in
//! parallel and returns when all are done. Threads are created once, so a call costs microseconds.

use std::sync::{Arc, Condvar, Mutex};

type Job = *const (dyn Fn(usize) + Sync);

struct State { generation: u64, job: Option<SendJob>, pending: usize }
#[derive(Clone, Copy)]
struct SendJob(Job);
unsafe impl Send for SendJob {}

pub struct Pool {
    n: usize,
    shared: Arc<(Mutex<State>, Condvar, Condvar)>,
}

impl Pool {
    pub fn new(n: usize) -> Pool {
        let shared = Arc::new((Mutex::new(State { generation: 0, job: None, pending: 0 }), Condvar::new(), Condvar::new()));
        for t in 1..n {
            let sh = shared.clone();
            std::thread::spawn(move || {
                let mut seen = 0;
                loop {
                    let job = {
                        let (m, start, _) = &*sh;
                        let mut s = m.lock().unwrap();
                        while s.generation == seen { s = start.wait(s).unwrap(); }
                        seen = s.generation;
                        s.job.unwrap()
                    };
                    unsafe { (*job.0)(t) };
                    let (m, _, done) = &*sh;
                    let mut s = m.lock().unwrap();
                    s.pending -= 1;
                    if s.pending == 0 { done.notify_one(); }
                }
            });
        }
        Pool { n, shared }
    }

    pub fn threads(&self) -> usize { self.n }

    pub fn run<F: Fn(usize) + Sync>(&self, f: F) {
        if self.n == 1 { f(0); return; }
        let job: &(dyn Fn(usize) + Sync) = &f;
        // the closure outlives every worker's use of it: we wait for pending == 0 before returning
        let job: Job = unsafe { std::mem::transmute(job as *const (dyn Fn(usize) + Sync)) };
        let (m, start, done) = &*self.shared;
        {
            let mut s = m.lock().unwrap();
            s.job = Some(SendJob(job));
            s.pending = self.n - 1;
            s.generation += 1;
            start.notify_all();
        }
        f(0);
        let mut s = m.lock().unwrap();
        while s.pending > 0 { s = done.wait(s).unwrap(); }
        s.job = None;
    }
}

/// Raw pointer wrapper so threads can write disjoint parts of one output buffer.
#[derive(Clone, Copy)]
pub struct Out(pub *mut f32);
unsafe impl Send for Out {}
unsafe impl Sync for Out {}
impl Out { pub fn ptr(&self) -> *mut f32 { self.0 } }
