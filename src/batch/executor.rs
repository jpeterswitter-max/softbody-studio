use super::Batch;
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};

/// Reusable CPU workers for batches. The requested concurrency includes the
/// caller, which executes the first partition directly on every dispatch.
#[derive(Debug)]
pub struct BatchExecutor {
    workers: Vec<Worker>,
}

impl BatchExecutor {
    /// Start `threads - 1` background workers. A single thread needs no workers.
    pub fn new(threads: usize) -> Result<Self, String> {
        let count = threads
            .checked_sub(1)
            .ok_or("thread count must be positive")?;
        let mut executor = Self {
            workers: Vec::new(),
        };
        executor
            .workers
            .try_reserve_exact(count)
            .map_err(|err| format!("could not reserve batch workers: {err}"))?;
        for index in 0..count {
            let (send, receive) = mpsc::channel::<Job>();
            let thread = thread::Builder::new()
                .name(format!("softbody-worker-{}", index + 1))
                .spawn(move || {
                    while let Ok(Job { run, completion }) = receive.recv() {
                        run();
                        drop(completion);
                    }
                })
                .map_err(|err| format!("could not start batch worker {}: {err}", index + 1))?;
            executor.workers.push(Worker { send, thread });
        }
        Ok(executor)
    }
}

impl Drop for BatchExecutor {
    fn drop(&mut self) {
        for Worker { send, thread } in self.workers.drain(..) {
            drop(send);
            let _ = thread.join();
        }
    }
}

impl<W: Send> Batch<W> {
    /// Apply the operation once per world using the executor and caller.
    /// Partitions and result order match [`Self::run`]. Callback panics are
    /// propagated after every launched partition has stopped borrowing worlds.
    pub fn run_with_executor<T: Send>(
        &mut self,
        executor: &mut BatchExecutor,
        operation: impl Fn(usize, &mut W) -> T + Sync,
    ) -> Result<Vec<T>, String> {
        let threads = (executor.workers.len() + 1).min(self.worlds.len());
        if threads == 1 {
            return self.run(1, operation);
        }
        let chunk_size = self.worlds.len().div_ceil(threads);
        let mut chunks = self.worlds.chunks_mut(chunk_size).enumerate();
        let (first, caller_chunk) = chunks.next().expect("batch is nonempty");
        let mut results: Vec<_> = (0..chunks.len()).map(|_| None).collect();
        let operation = &operation;
        let run = move |index, chunk: &mut [W]| {
            chunk
                .iter_mut()
                .enumerate()
                .map(|(offset, world)| operation(index * chunk_size + offset, world))
                .collect::<Vec<T>>()
        };

        let caller = with_jobs(|scope| {
            for (((index, chunk), result), worker) in
                chunks.zip(&mut results).zip(&executor.workers)
            {
                scope.submit(worker, move || {
                    *result = Some(catch_unwind(AssertUnwindSafe(|| run(index, chunk))));
                })?;
            }
            Ok::<_, String>(catch_unwind(AssertUnwindSafe(|| run(first, caller_chunk))))
        })?;

        let mut output = caller.unwrap_or_else(|panic| resume_unwind(panic));
        for result in results {
            match result.ok_or("batch worker exited before completing its partition")? {
                Ok(mut chunk) => output.append(&mut chunk),
                Err(panic) => resume_unwind(panic),
            }
        }
        Ok(output)
    }
}

#[derive(Debug)]
struct Worker {
    send: mpsc::Sender<Job>,
    thread: JoinHandle<()>,
}

type Work<'scope> = Box<dyn FnOnce() + Send + 'scope>;

struct Job {
    run: Work<'static>,
    // Keep this field after `run` so dropping a queued job releases the
    // callback and its captures before closing the completion channel.
    completion: Ticket,
}

struct Ticket(mpsc::Sender<()>);

impl Drop for Ticket {
    fn drop(&mut self) {
        // Synchronize writes to the borrowed result slot with the caller.
        let _ = self.0.send(());
    }
}

struct Completion {
    sender: Option<mpsc::Sender<()>>,
    receiver: mpsc::Receiver<()>,
}

impl Drop for Completion {
    fn drop(&mut self) {
        drop(self.sender.take());
        // Drain all completion messages. Disconnection proves every job
        // released its token, even when a send failed or the caller unwound.
        while self.receiver.recv().is_ok() {}
    }
}

struct Scope<'scope, 'env: 'scope> {
    completion: &'scope mpsc::Sender<()>,
    lifetime: PhantomData<(&'scope mut &'scope (), &'env mut &'env ())>,
}

impl<'scope> Scope<'scope, '_> {
    fn submit(
        &'scope self,
        worker: &Worker,
        run: impl FnOnce() + Send + 'scope,
    ) -> Result<(), String> {
        let completion = Ticket(self.completion.clone());
        let run: Work<'scope> = Box::new(run);
        // SAFETY: The invariant scope bounds the borrows in `run`. The enclosing
        // barrier waits before control can return to those borrowers. Its token
        // is released only after `run` is consumed or dropped by send cleanup.
        let run = unsafe { std::mem::transmute::<Work<'scope>, Work<'static>>(run) };
        worker
            .send
            .send(Job { run, completion })
            .map_err(|_| "batch worker disconnected during dispatch".into())
    }
}

fn with_jobs<'env, R>(run: impl for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> R) -> R {
    let (sender, receiver) = mpsc::channel();
    let completion = Completion {
        sender: Some(sender),
        receiver,
    };
    let scope = Scope {
        completion: completion
            .sender
            .as_ref()
            .expect("completion sender is present"),
        lifetime: PhantomData,
    };
    run(&scope)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};
    use std::time::Duration;

    #[test]
    fn scoped_workers_accept_borrowed_worlds_operations_and_results() {
        let mut states = [4, 9, 2, 3, 1];
        let labels: Vec<_> = (0..states.len()).map(|i| format!("world {i}")).collect();
        let mut batch = Batch::new(states.iter_mut().collect()).unwrap();
        let mut executor = BatchExecutor::new(3).unwrap();
        let act = |i: usize, world: &mut &mut usize| {
            **world += i;
            (labels[i].as_str(), **world)
        };
        let output = batch.run_with_executor(&mut executor, act).unwrap();
        assert_eq!(
            output,
            [
                ("world 0", 4),
                ("world 1", 10),
                ("world 2", 4),
                ("world 3", 6),
                ("world 4", 5)
            ]
        );
        assert_eq!(states, [4, 10, 4, 6, 5]);
    }

    #[test]
    fn caller_and_reused_worker_ids_follow_legacy_chunks() {
        assert!(BatchExecutor::new(0).is_err());
        assert!(BatchExecutor::new(usize::MAX).is_err());
        let caller = thread::current().id();
        let mut serial = BatchExecutor::new(1).unwrap();
        let mut parallel = BatchExecutor::new(4).unwrap();
        let mut batch = Batch::replicated((), 5).unwrap();
        let get_thread = |_: usize, _: &mut ()| thread::current().id();
        assert_eq!(
            batch.run_with_executor(&mut serial, get_thread).unwrap(),
            vec![caller; 5]
        );
        let first = batch.run_with_executor(&mut parallel, get_thread).unwrap();
        let second = batch.run_with_executor(&mut parallel, get_thread).unwrap();
        assert_eq!(first, second);
        assert_eq!(first[..2], [caller; 2]);
        assert_eq!(first[2], first[3]);
        assert_ne!(first[2], caller);
        assert_ne!(first[4], caller);
        assert_ne!(first[2], first[4]);

        let mut one = Batch::replicated((), 1).unwrap();
        assert_eq!(
            one.run_with_executor(&mut parallel, get_thread).unwrap(),
            vec![caller]
        );
        let mut two = Batch::replicated((), 2).unwrap();
        assert_eq!(
            two.run_with_executor(&mut parallel, get_thread).unwrap(),
            vec![caller, first[2]]
        );
        let mut legacy = Batch::new(vec![4, 9, 2, 3, 1]).unwrap();
        let mut reused = legacy.clone();
        let sparse = |index, world: &mut usize| match index {
            0 | 4 => {
                *world += index;
                Some(*world)
            }
            _ => None,
        };
        assert_eq!(
            legacy.run(4, sparse),
            reused.run_with_executor(&mut parallel, sparse)
        );
        assert_eq!(legacy.worlds(), reused.worlds());
    }

    #[test]
    fn caller_and_worker_panics_drain_partitions_and_workers_remain_reusable() {
        let mut executor = BatchExecutor::new(3).unwrap();
        let mut batch = Batch::replicated(0_usize, 3).unwrap();
        for panics_at in [0_usize, 1] {
            let all_started = Barrier::new(3);
            let panic = catch_unwind(AssertUnwindSafe(|| {
                batch
                    .run_with_executor(&mut executor, |index, world| {
                        all_started.wait();
                        if index == panics_at {
                            std::panic::panic_any(index);
                        }
                        if index == 2 {
                            thread::sleep(Duration::from_millis(15));
                        }
                        *world += 1;
                    })
                    .unwrap();
            }))
            .unwrap_err();
            assert_eq!(panic.downcast_ref::<usize>(), Some(&panics_at));
        }
        assert_eq!(batch.worlds(), &[1, 1, 2]);
        assert_eq!(
            batch
                .run_with_executor(&mut executor, |index, world| index + *world)
                .unwrap(),
            [1, 2, 4]
        );
    }

    #[test]
    fn partial_dispatch_error_waits_for_preceding_jobs() {
        let mut executor = BatchExecutor::new(3).unwrap();
        let (disconnected, receiver) = mpsc::channel();
        drop(receiver);
        executor.workers[1].send = disconnected;
        let mut batch = Batch::replicated(0_usize, 3).unwrap();
        let error = batch
            .run_with_executor(&mut executor, |index, world| {
                assert_eq!(index, 1);
                thread::sleep(Duration::from_millis(15));
                *world = 12;
            })
            .unwrap_err();
        assert!(error.contains("disconnected"));
        assert_eq!(batch.worlds(), &[0, 12, 0]);
    }

    #[test]
    fn executor_drop_joins_worker_teardown() {
        struct CountExit(Arc<AtomicUsize>);
        impl Drop for CountExit {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        thread_local! {
            static ON_EXIT: RefCell<Option<CountExit>> = const { RefCell::new(None) };
        }
        let exited = Arc::new(AtomicUsize::new(0));
        let mut executor = BatchExecutor::new(3).unwrap();
        let mut batch = Batch::replicated((), 3).unwrap();
        batch
            .run_with_executor(&mut executor, |index, _| {
                if index != 0 {
                    ON_EXIT.with(|on_exit| {
                        *on_exit.borrow_mut() = Some(CountExit(Arc::clone(&exited)))
                    });
                }
            })
            .unwrap();
        assert_eq!(exited.load(Ordering::Relaxed), 0);
        drop(executor);
        assert_eq!(exited.load(Ordering::Relaxed), 2);
    }
}
