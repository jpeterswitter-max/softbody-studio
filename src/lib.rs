//! CPU simulation of flexible rods, cloth and solids, with independent batched worlds.

pub mod batch;
pub mod cloth;
pub mod coupling;
pub mod hinge;
pub mod rod;
pub mod solid;

mod ffi;
mod geometry;
mod mesh;
mod nodal_forces;
#[cfg(any(test, all(target_arch = "wasm32", target_os = "unknown")))]
mod studio;
mod vector;

pub use geometry::Collider;
pub use mesh::{MeshCollider, MeshHit, TriangleMesh};
pub use vector::Vec3;

/// Settings for one control frame. Length, time, mass and force use SI units.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct StepConfig {
    /// Duration of the full control frame, in seconds.
    pub dt: f64,
    pub substeps: usize,
    pub iterations: usize,
    pub gravity: Vec3,
    /// Exponential velocity decay rate, in inverse seconds.
    pub damping: f64,
}

impl Default for StepConfig {
    fn default() -> Self {
        Self {
            dt: 1.0 / 60.0,
            substeps: 8,
            iterations: 2,
            gravity: Vec3::new(0.0, 0.0, -9.81),
            damping: 0.5,
        }
    }
}

impl StepConfig {
    pub fn validate(self) -> Result<(), String> {
        if !self.dt.is_finite() || self.dt <= 0.0 || self.substeps == 0 || self.iterations == 0 {
            return Err("duration, substeps and iterations must be positive".into());
        }
        if !self.gravity.is_finite() || !self.damping.is_finite() || self.damping < 0.0 {
            return Err("gravity must be finite and damping finite and nonnegative".into());
        }
        let substep = self.dt / self.substeps as f64;
        let h_squared = substep * substep;
        if !h_squared.is_normal() || !h_squared.recip().is_finite() {
            return Err("substep duration is outside the supported numerical range".into());
        }
        Ok(())
    }
}
