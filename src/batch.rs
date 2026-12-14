//! Independent CPU simulation worlds in stable input order.

mod executor;
pub use executor::BatchExecutor;

/// Homogeneous or heterogeneous worlds, depending on the concrete world type.
#[derive(Clone, Debug)]
pub struct Batch<W> {
    worlds: Vec<W>,
}

impl<W> Batch<W> {
    pub fn new(worlds: Vec<W>) -> Result<Self, String> {
        if worlds.is_empty() {
            return Err("a batch must have at least one world".into());
        }
        Ok(Self { worlds })
    }

    pub fn worlds(&self) -> &[W] {
        &self.worlds
    }

    pub fn worlds_mut(&mut self) -> &mut [W] {
        &mut self.worlds
    }
}

impl<W: Clone> Batch<W> {
    pub fn replicated(world: W, count: usize) -> Result<Self, String> {
        Self::new(vec![world; count])
    }
}

impl<W: Send> Batch<W> {
    /// Apply the operation once per world with disjoint mutable state.
    /// Results are returned in world order, independent of the thread count.
    /// A rollout can run many control frames inside the operation to amortize dispatch.
    pub fn run<T: Send>(
        &mut self,
        threads: usize,
        operation: impl Fn(usize, &mut W) -> T + Sync,
    ) -> Result<Vec<T>, String> {
        if threads == 0 {
            return Err("thread count must be positive".into());
        }
        let threads = threads.min(self.worlds.len());
        if threads == 1 {
            return Ok(self
                .worlds
                .iter_mut()
                .enumerate()
                .map(|(i, world)| operation(i, world))
                .collect());
        }
        let chunk_size = self.worlds.len().div_ceil(threads);
        let operation = &operation;
        let worker = move |chunk_index, chunk: &mut [W]| {
            let offset = chunk_index * chunk_size;
            chunk
                .iter_mut()
                .enumerate()
                .map(|(i, world)| operation(offset + i, world))
                .collect::<Vec<_>>()
        };
        Ok(std::thread::scope(|scope| {
            let mut chunks = self.worlds.chunks_mut(chunk_size).enumerate();
            let (index, caller_chunk) = chunks.next().expect("batch is nonempty");
            let handles: Vec<_> = chunks
                .map(|(i, chunk)| scope.spawn(move || worker(i, chunk)))
                .collect();
            let mut output = worker(index, caller_chunk);
            for handle in handles {
                match handle.join() {
                    Ok(mut chunk) => output.append(&mut chunk),
                    Err(panic) => std::panic::resume_unwind(panic),
                }
            }
            output
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::Batch;

    #[test]
    fn results_and_mutations_are_world_local_across_thread_counts() {
        let mut serial = Batch::new(vec![4, 9, 2, 3, 1]).unwrap();
        let mut parallel = serial.clone();
        let act = |world, state: &mut usize| {
            *state += world;
            *state
        };
        assert_eq!(serial.run(1, act), parallel.run(3, act));
        assert_eq!(serial.worlds(), &[4, 10, 4, 6, 5]);
        assert_eq!(serial.worlds(), parallel.worlds());
    }
}
