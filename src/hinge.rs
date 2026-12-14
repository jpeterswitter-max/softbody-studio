//! Passive one-axis hinge dynamics with a torsional spring and inelastic stops.

/// Inertia, spring, damping and travel limits about a single fixed axis.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct HingeParameters {
    pub inertia_kg_m2: f64,
    pub stiffness_nm_per_rad: f64,
    pub damping_nm_s_per_rad: f64,
    /// Spring equilibrium angle. It may be outside the travel range under preload.
    pub rest_angle_rad: f64,
    pub lower_rad: f64,
    pub upper_rad: f64,
}

/// Angular position and signed angular speed around the configured axis.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct HingeState {
    pub angle_rad: f64,
    pub velocity_rad_s: f64,
}

impl HingeParameters {
    pub fn validate(self) -> Result<(), String> {
        if !self.inertia_kg_m2.is_finite() || self.inertia_kg_m2 <= 0.0 {
            return Err("hinge inertia must be finite and positive".into());
        }
        if !self.stiffness_nm_per_rad.is_finite()
            || self.stiffness_nm_per_rad < 0.0
            || !self.damping_nm_s_per_rad.is_finite()
            || self.damping_nm_s_per_rad < 0.0
        {
            return Err("hinge stiffness and damping must be finite and nonnegative".into());
        }
        if !self.rest_angle_rad.is_finite()
            || !self.lower_rad.is_finite()
            || !self.upper_rad.is_finite()
            || self.lower_rad > self.upper_rad
        {
            return Err("hinge rest angle and ordered limits must be finite".into());
        }
        Ok(())
    }

    /// Advance one step under a constant generalized torque in N·m along the positive axis.
    /// The torsional spring and viscous friction use backward Euler. Limits
    /// project the result to the admissible angle interval and remove outward
    /// speed inelastically. Outward speed supplied at an existing limit is also
    /// removed before solving. Impact within a step is handled at its end.
    /// Equal limits model a locked hinge.
    pub fn advance(
        self,
        state: HingeState,
        dt: f64,
        applied_torque_nm: f64,
    ) -> Result<HingeState, String> {
        self.validate()?;
        self.validate_state(state)?;
        if !dt.is_finite() || dt <= 0.0 || !applied_torque_nm.is_finite() {
            return Err("hinge needs a finite positive step and finite applied torque".into());
        }
        if self.lower_rad == self.upper_rad {
            return Ok(HingeState {
                angle_rad: self.lower_rad,
                velocity_rad_s: 0.0,
            });
        }

        let angle = state.angle_rad;
        let mut velocity = state.velocity_rad_s;
        if (angle == self.lower_rad && velocity < 0.0)
            || (angle == self.upper_rad && velocity > 0.0)
        {
            velocity = 0.0;
        }

        // Eliminate the new angle using θ₁ = θ₀ + hω₁. Compute the free-speed
        // contribution as a ratio so a freely turning hinge preserves its speed
        // even when directly forming Iω₀ would overflow.
        let inertia = self.inertia_kg_m2;
        let stiffness = self.stiffness_nm_per_rad;
        let diagonal = (stiffness * dt).mul_add(dt, inertia + self.damping_nm_s_per_rad * dt);
        let net_torque = if stiffness == 0.0 {
            applied_torque_nm
        } else {
            stiffness.mul_add(self.rest_angle_rad - angle, applied_torque_nm)
        };
        let impulse = net_torque * dt;
        if !diagonal.is_finite() || !impulse.is_finite() {
            return Err(
                "hinge step produced an unrepresentable impulse or effective inertia".into(),
            );
        }
        let next_velocity = velocity.mul_add(inertia / diagonal, impulse / diagonal);
        let next_angle = next_velocity.mul_add(dt, angle);
        if !next_velocity.is_finite() || !next_angle.is_finite() {
            return Err("hinge step produced an unrepresentable angular state".into());
        }

        let mut next = HingeState {
            angle_rad: next_angle.clamp(self.lower_rad, self.upper_rad),
            velocity_rad_s: next_velocity,
        };
        if next.angle_rad == self.lower_rad {
            next.velocity_rad_s = next.velocity_rad_s.max(0.0);
        } else if next.angle_rad == self.upper_rad {
            next.velocity_rad_s = next.velocity_rad_s.min(0.0);
        }
        Ok(next)
    }

    pub(crate) fn validate_state(self, state: HingeState) -> Result<(), String> {
        if !state.angle_rad.is_finite() || !state.velocity_rad_s.is_finite() {
            return Err("hinge state must be finite".into());
        }
        if state.angle_rad < self.lower_rad || state.angle_rad > self.upper_rad {
            return Err("hinge state angle is outside its travel limits".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn free() -> HingeParameters {
        HingeParameters {
            inertia_kg_m2: 2.0,
            stiffness_nm_per_rad: 0.0,
            damping_nm_s_per_rad: 0.0,
            rest_angle_rad: 0.0,
            lower_rad: -10.0,
            upper_rad: 10.0,
        }
    }

    #[test]
    fn free_hinge_keeps_momentum_and_integrates_applied_torque() {
        let parameters = free();
        let state = HingeState {
            angle_rad: -0.2,
            velocity_rad_s: 0.7,
        };
        let dt = 0.1;
        let torque = 1.5;
        let next = parameters.advance(state, dt, torque).unwrap();
        assert!(
            (parameters.inertia_kg_m2 * (next.velocity_rad_s - state.velocity_rad_s) - torque * dt)
                .abs()
                < 1e-15
        );
        assert!((next.angle_rad - state.angle_rad - dt * next.velocity_rad_s).abs() < 1e-15);

        let heavy = HingeParameters {
            inertia_kg_m2: f64::MAX,
            ..free()
        };
        let fast = HingeState {
            velocity_rad_s: 4.0,
            ..state
        };
        let next = heavy.advance(fast, dt, 0.0).unwrap();
        assert_eq!(next.velocity_rad_s, fast.velocity_rad_s);
        assert!((next.angle_rad - 0.2).abs() < 1e-15);
    }

    #[test]
    fn damped_free_hinge_matches_closed_form_backward_euler() {
        let parameters = HingeParameters {
            damping_nm_s_per_rad: 3.0,
            ..free()
        };
        let initial = HingeState {
            angle_rad: -0.3,
            velocity_rad_s: 2.0,
        };
        let dt = 0.1;
        let steps = 12;
        let mut state = initial;
        for _ in 0..steps {
            state = parameters.advance(state, dt, 0.0).unwrap();
        }
        let ratio = parameters.inertia_kg_m2
            / (parameters.inertia_kg_m2 + dt * parameters.damping_nm_s_per_rad);
        let decay = ratio.powi(steps);
        assert!((state.velocity_rad_s - initial.velocity_rad_s * decay).abs() < 1e-14);
        let expected_angle =
            initial.angle_rad + dt * initial.velocity_rad_s * ratio * (1.0 - decay) / (1.0 - ratio);
        assert!((state.angle_rad - expected_angle).abs() < 1e-14);
    }

    #[test]
    fn spring_under_constant_torque_matches_discrete_oscillation() {
        let parameters = HingeParameters {
            stiffness_nm_per_rad: 8.0,
            rest_angle_rad: 0.5,
            ..free()
        };
        let initial = HingeState {
            angle_rad: -0.4,
            velocity_rad_s: 0.8,
        };
        let dt = 0.05;
        let steps = 20;
        let torque = 1.5;
        let mut state = initial;
        for _ in 0..steps {
            state = parameters.advance(state, dt, torque).unwrap();
        }
        let equilibrium = parameters.rest_angle_rad + torque / parameters.stiffness_nm_per_rad;
        let frequency = (parameters.stiffness_nm_per_rad / parameters.inertia_kg_m2).sqrt();
        let scaled_step = dt * frequency;
        let amplitude = 1.0 / (1.0 + scaled_step * scaled_step).sqrt().powi(steps);
        let (sin, cos) = (steps as f64 * scaled_step.atan()).sin_cos();
        let offset = initial.angle_rad - equilibrium;
        let expected_angle =
            equilibrium + amplitude * (offset * cos + initial.velocity_rad_s / frequency * sin);
        let expected_velocity =
            amplitude * (-offset * frequency * sin + initial.velocity_rad_s * cos);
        assert!((state.angle_rad - expected_angle).abs() < 1e-13);
        assert!((state.velocity_rad_s - expected_velocity).abs() < 1e-13);
    }

    #[test]
    fn passive_hinge_dissipates_energy() {
        let parameters = HingeParameters {
            stiffness_nm_per_rad: 8.0,
            damping_nm_s_per_rad: 0.7,
            rest_angle_rad: -0.25,
            ..free()
        };
        let energy = |state: HingeState| {
            let offset = state.angle_rad - parameters.rest_angle_rad;
            0.5 * (parameters.inertia_kg_m2 * state.velocity_rad_s.powi(2)
                + parameters.stiffness_nm_per_rad * offset.powi(2))
        };
        let mut state = HingeState {
            angle_rad: 0.5,
            velocity_rad_s: 1.2,
        };
        let h = 0.06;
        for _ in 0..50 {
            let next = parameters.advance(state, h, 0.0).unwrap();
            let loss = h * parameters.damping_nm_s_per_rad * next.velocity_rad_s.powi(2)
                + 0.5
                    * parameters.inertia_kg_m2
                    * (next.velocity_rad_s - state.velocity_rad_s).powi(2)
                + 0.5
                    * parameters.stiffness_nm_per_rad
                    * (next.angle_rad - state.angle_rad).powi(2);
            assert!((energy(state) - energy(next) - loss).abs() < 1e-13);
            assert!(energy(next) <= energy(state));
            state = next;
        }
    }

    #[test]
    fn limits_stop_outward_speed_and_allow_release() {
        let parameters = HingeParameters {
            lower_rad: -0.2,
            upper_rad: 0.2,
            ..free()
        };
        for direction in [-1.0, 1.0] {
            let initial = HingeState {
                angle_rad: 0.0,
                velocity_rad_s: 2.0 * direction,
            };
            let stopped = parameters.advance(initial, 0.1, 0.0).unwrap();
            assert_eq!(
                stopped,
                HingeState {
                    angle_rad: direction * 0.2,
                    velocity_rad_s: 0.0
                }
            );
            assert_eq!(
                parameters.advance(stopped, 0.1, direction).unwrap(),
                stopped
            );
            let outward_input = HingeState {
                velocity_rad_s: direction * 5.0,
                ..stopped
            };
            let released = parameters.advance(outward_input, 0.1, -direction).unwrap();
            assert!((released.angle_rad - direction * 0.195).abs() < 1e-15);
            assert!((released.velocity_rad_s + direction * 0.05).abs() < 1e-15);
        }

        let preloaded = HingeParameters {
            stiffness_nm_per_rad: 10.0,
            rest_angle_rad: 2.0,
            ..parameters
        };
        let upper = HingeState {
            angle_rad: 0.2,
            velocity_rad_s: 0.0,
        };
        assert_eq!(preloaded.advance(upper, 0.1, -17.0).unwrap(), upper);
        assert!(preloaded.advance(upper, 0.1, -19.0).unwrap().angle_rad < upper.angle_rad);
        let locked = HingeParameters {
            lower_rad: upper.angle_rad,
            ..parameters
        };
        assert_eq!(locked.advance(upper, 0.1, f64::MAX).unwrap(), upper);
    }

    #[test]
    fn rejects_invalid_or_unrepresentable_inputs() {
        let valid = free();
        let at_rest = HingeState::default();
        for parameters in [
            HingeParameters {
                inertia_kg_m2: 0.0,
                ..valid
            },
            HingeParameters {
                stiffness_nm_per_rad: f64::NAN,
                ..valid
            },
            HingeParameters {
                damping_nm_s_per_rad: -1.0,
                ..valid
            },
            HingeParameters {
                rest_angle_rad: f64::INFINITY,
                ..valid
            },
            HingeParameters {
                lower_rad: 20.0,
                ..valid
            },
        ] {
            assert!(parameters.advance(at_rest, 0.1, 0.0).is_err());
        }
        assert!(valid.advance(at_rest, 0.0, 0.0).is_err());
        assert!(valid.advance(at_rest, 0.1, f64::INFINITY).is_err());
        assert!(
            valid
                .advance(
                    HingeState {
                        angle_rad: 11.0,
                        ..at_rest
                    },
                    0.1,
                    0.0
                )
                .is_err()
        );
        assert!(
            valid
                .advance(
                    HingeState {
                        velocity_rad_s: f64::NAN,
                        ..at_rest
                    },
                    0.1,
                    0.0
                )
                .is_err()
        );
        assert!(valid.advance(at_rest, 2.0, f64::MAX).is_err());
        assert!(
            HingeParameters {
                stiffness_nm_per_rad: f64::MAX,
                ..valid
            }
            .advance(at_rest, 2.0, 0.0)
            .is_err()
        );
        assert!(
            HingeParameters {
                inertia_kg_m2: 0.01,
                ..valid
            }
            .advance(at_rest, 0.1, f64::MAX)
            .is_err()
        );
    }
}
