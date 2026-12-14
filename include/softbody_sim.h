#ifndef SOFTBODY_SIM_H
#define SOFTBODY_SIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SbsHandle SbsHandle;
typedef struct SbsMesh SbsMesh;
typedef struct SbsCheckpoint SbsCheckpoint;
typedef struct SbsSolidModel SbsSolidModel;

typedef struct { double x, y, z; } SbsVec3;

typedef struct {
    double axial_stiffness_n, bending_stiffness_nm2, radius_m;
} SbsRodMaterial;

typedef struct {
    double area_density, stretch_compliance, shear_compliance;
    double bend_compliance, collision_radius;
} SbsClothMaterial;

typedef struct {
    double density_kg_m3, young_modulus_pa, poisson_ratio, radius_m;
} SbsSolidMaterial;

typedef struct {
    double dt;
    size_t substeps, iterations;
    SbsVec3 gravity;
    double damping;
} SbsStepConfig;

typedef struct {
    double inertia_kg_m2, stiffness_nm_per_rad, damping_nm_s_per_rad;
    double rest_angle_rad, lower_rad, upper_rad;
} SbsHingeParameters;

typedef struct {
    double angle_rad, velocity_rad_s;
} SbsHingeState;

typedef struct {
    /* 1 = plane (vector is the normal, parameter is the signed origin distance).
       2 = sphere (vector is the center, parameter is the radius). */
    uint32_t tag;
    SbsVec3 vector;
    double parameter, friction;
} SbsCollider;

typedef struct {
    const SbsMesh *mesh;
    SbsVec3 translation;
    double rotation_wxyz[4];
    double friction;
    double normal_compliance; /* metres per newton; 0 selects rigid projection */
} SbsMeshInstance;

typedef struct {
    SbsMeshInstance pose;
    SbsVec3 linear_velocity; /* m/s at pose.translation in world axes */
    SbsVec3 angular_velocity; /* rad/s in world axes */
} SbsMovingMeshInstance;

typedef struct {
    double mass_kg, stiffness_n_m, damping_n_s_m, target_m, lower_m, upper_m;
} SbsSliderParameters;

typedef struct {
    double position_m, speed_m_s;
} SbsSliderState;

typedef struct {
    size_t mesh_index; /* index within this world's mesh list */
    SbsVec3 axis; /* signed axis in world coordinates */
    double reference_position_m;
    SbsSliderParameters parameters;
    SbsSliderState state;
    double external_force_n;
} SbsCoupledSlider;

typedef struct {
    const SbsVec3 *targets;
    size_t target_count;
    const SbsCollider *colliders;
    size_t collider_count;
    const SbsMovingMeshInstance *meshes;
    size_t mesh_count;
    const size_t *mesh_offsets;
    const SbsCoupledSlider *sliders;
    size_t slider_count;
    const size_t *slider_offsets;
    size_t offset_count;
} SbsSliderBatchInput;

typedef struct {
    size_t max_trials;
    double tolerance_m, trust_radius_m;
} SbsSliderCouplingOptions;

typedef struct {
    SbsSliderState state;
    double contact_force_n; /* signed candidate axial force for statuses 1 and 2 */
} SbsCoupledSliderResult;

typedef struct {
    double residual_m;
    size_t trials;
    uint32_t status; /* 0 skipped, 1 advanced, 2 residual above tolerance, 3 numerical failure */
} SbsSliderWorldResult;

typedef struct {
    size_t mesh_index; /* index within this world's mesh list */
    SbsVec3 pivot, axis; /* world coordinates */
    double reference_angle_rad; /* angle of the supplied mesh pose */
    SbsHingeParameters parameters;
    SbsHingeState state;
    double external_torque_nm;
} SbsCoupledHinge;

typedef struct {
    const SbsVec3 *targets;
    size_t target_count;
    const SbsCollider *colliders;
    size_t collider_count;
    const SbsMovingMeshInstance *meshes;
    size_t mesh_count;
    const size_t *mesh_offsets;
    const SbsCoupledHinge *hinges;
    size_t hinge_count;
    const size_t *hinge_offsets;
    size_t offset_count;
} SbsCoupledInput;

typedef struct {
    size_t max_trials;
    double tolerance_rad, trust_radius_rad;
    int32_t require_convergence; /* 1 = reject above tolerance, 0 = allow */
} SbsCoupledOptions;

typedef struct {
    SbsHingeState state;
    double contact_torque_nm; /* candidate torque even if its world is rejected */
} SbsCoupledHingeResult;

typedef struct {
    double residual_rad;
    size_t trials;
    int32_t accepted, converged;
} SbsCoupledWorldResult;

typedef struct {
    SbsCoupledHingeResult last_result;
    double mean_contact_torque_nm;
} SbsCoupledHingeBlockHingeResult;

typedef struct {
    SbsCoupledWorldResult last_result;
    size_t steps_completed, total_trials;
} SbsCoupledHingeBlockWorldResult;

typedef struct {
    SbsCoupledHingeBlockWorldResult block;
    size_t predictions_attempted, predictions_accepted;
    double max_accepted_residual_rad;
} SbsPredictedCoupledHingeBlockWorldResult;

typedef struct {
    SbsVec3 force_n, torque_nm;
} SbsMeshReaction;

typedef struct {
    SbsVec3 force_n;
    SbsVec3 torque_nm;
} SbsPlaneReaction;

typedef struct {
    size_t plane, vertex;
    SbsVec3 force_n, torque_nm;
} SbsPlaneContact;

typedef struct { size_t vertex, face[3]; double weights[3]; } SbsInterfacePoint;
typedef struct {
    SbsVec3 normal;
    double friction, max_offset_m, tolerance_m;
} SbsSolidInterface;
typedef struct {
    SbsVec3 force_on_second_n;
    double gap_m, offset_m;
} SbsInterfaceReading;

typedef struct { SbsInterfacePoint point; SbsInterfaceReading reading; } SbsProjectedReading;
/* Same atomic pair semantics as sbs_step_solid_interface. Provide one probe
   per first-body vertex and a single-valued second-body patch. face_count
   counts triangles. Rows contain the end mapping and frame-average force. */
int sbs_step_projected_interface(SbsHandle *first, SbsHandle *second,
    SbsStepConfig config, SbsSolidInterface patch, const size_t *vertices,
    size_t vertex_count, const size_t (*faces)[3], size_t face_count,
    const SbsVec3 *left_targets, size_t left_count, const SbsVec3 *right_targets,
    size_t right_count, SbsProjectedReading *output, size_t count);

/* XPBD small sliding, fixed normal from first to second. Distinct handles,
   equal world counts. Target arrays are optional, as in sbs_step. Provide
   worlds * point_count readings, world-major with no buffer aliasing.
   Failure leaves both batches and the output unchanged. */
int sbs_step_solid_interface(SbsHandle *first, SbsHandle *second,
    SbsStepConfig config, SbsSolidInterface patch, const SbsInterfacePoint *points,
    size_t point_count, const SbsVec3 *left_targets, size_t left_count,
    const SbsVec3 *right_targets, size_t right_count, SbsInterfaceReading *output, size_t count);

typedef struct {
    double max_abs_stretch, max_bend_error_rad, max_penetration_m;
    size_t active_contacts;
    /* Cloth and solids report NaN for these forces. */
    double peak_tension_n, peak_contact_force_n;
} SbsDiagnostics;

typedef struct {
    /* Principal strain and relative volume metrics are dimensionless. */
    double max_abs_stretch, max_abs_green_strain, max_abs_volume_change, min_volume_ratio;
    double max_penetration_m;
    size_t active_contacts; /* Boundary vertices corrected in the final substep. */
} SbsSolidDiagnostics;

typedef struct {
    /* World-space Cauchy stress in Pa, tension positive, xx yy zz xy xz yz. */
    double cauchy_pa[6];
    double strain_energy_j, volume_ratio;
} SbsSolidElementResponse;

enum {
    SBS_SOLID_ADAPTIVE_SKIPPED = 0,
    SBS_SOLID_ADAPTIVE_ADVANCED = 1,
    SBS_SOLID_ADAPTIVE_INVERTED_OR_COLLAPSED = 2,
    SBS_SOLID_ADAPTIVE_NUMERICAL_FAILURE = 3,
    SBS_SOLID_ADAPTIVE_ACCURACY_TOLERANCE = 4,
    SBS_SOLID_ADAPTIVE_NO_VALID_COMPARISON = 5,
    SBS_SOLID_ADAPTIVE_VOLUME_FLOOR = 6,
    SBS_SOLID_ADAPTIVE_MESH_CONTACT_UNRESOLVED = 7
};

typedef struct {
    uint32_t status;
    size_t attempts;
    size_t substeps;
} SbsSolidAdaptiveReport;

typedef struct {
    uint32_t status;
    size_t attempts;
    size_t substeps;
    size_t comparisons;
    /* Largest final nodal displacement between the last adjacent valid trials.
       NaN when the last attempt has no estimate. */
    double estimated_position_error_m;
} SbsSolidAccuracyReport;

typedef struct {
    SbsSolidAccuracyReport adaptive;
    /* Applied element corrections in the last attempted frame. */
    size_t volume_projections;
    /* Minimum signed ratio measured at completed substeps in that attempt.
       NaN when no ratio was measured. */
    double minimum_substep_volume_ratio;
} SbsSolidVolumeReport;

uint32_t sbs_abi_version(void);
/* Thread-local and valid until that thread's next error. */
const char *sbs_last_error(void);

/* Integrate independent passive hinges. Each array has count entries. Supply
   external torques in N m. Output must be distinct and is written on success. */
int sbs_advance_hinges(double dt, const SbsHingeParameters *parameters,
    const SbsHingeState *states, const double *torques, SbsHingeState *output, size_t count);

/* Geometry is copied and built once. Pass 3 * triangle_count vertex indices. */
SbsMesh *sbs_mesh_create(const SbsVec3 *vertices, size_t vertex_count,
    const size_t *triangles, size_t triangle_count);
/* A mesh can be shared across steps or batches. Keep its handle live for each call. */
void sbs_mesh_destroy(SbsMesh *mesh);

SbsHandle *sbs_rod_create(const SbsVec3 *rest, const double *mass, size_t vertices,
    const size_t *pins, size_t pin_count, SbsRodMaterial material, size_t worlds, size_t threads);
/* The materials array has one entry per world. Geometry and nodal masses are shared. */
SbsHandle *sbs_rod_create_materials(const SbsVec3 *rest, const double *mass, size_t vertices,
    const size_t *pins, size_t pin_count, const SbsRodMaterial *materials,
    size_t material_count, size_t worlds, size_t threads);
/* triangles contains 3 * triangle_count consecutive indices, grouped into triples. */
SbsHandle *sbs_cloth_create(const SbsVec3 *rest, size_t vertices,
    const size_t *triangles, size_t triangle_count, const size_t *pins, size_t pin_count,
    SbsClothMaterial material, size_t worlds, size_t threads);
/* The materials array has one entry per world and the geometry is shared. */
SbsHandle *sbs_cloth_create_materials(const SbsVec3 *rest, size_t vertices,
    const size_t *triangles, size_t triangle_count, const size_t *pins, size_t pin_count,
    const SbsClothMaterial *materials, size_t material_count, size_t worlds, size_t threads);
/* tetrahedra contains 4 * tet_count indices in groups of four. Geometry and
   material are shared across worlds. Solid contact supports planes and spheres. */
SbsHandle *sbs_solid_create(const SbsVec3 *rest, size_t vertices,
    const size_t *tetrahedra, size_t tet_count, const size_t *pins, size_t pin_count,
    SbsSolidMaterial material, size_t worlds, size_t threads);
/* Create worlds with one material per world and one shared rest mesh. */
SbsHandle *sbs_solid_create_materials(const SbsVec3 *rest, size_t vertices,
    const size_t *tetrahedra, size_t tet_count, const size_t *pins, size_t pin_count,
    const SbsSolidMaterial *materials, size_t material_count, size_t worlds, size_t threads);
/* Copy the inputs and validate a model once for reuse across independent batches.
   Pin order determines the order of anchor commands on each resulting batch. */
SbsSolidModel *sbs_solid_model_create(const SbsVec3 *rest, size_t vertices,
    const size_t *tetrahedra, size_t tet_count, const size_t *pins, size_t pin_count,
    SbsSolidMaterial material);
/* Each batch starts at rest and retains the shared model. Keep the model handle
   live until calls to this function return. */
SbsHandle *sbs_solid_model_batch(const SbsSolidModel *model, size_t worlds, size_t threads);
/* Override the model material with one row per world, keeping the same rest mesh. */
SbsHandle *sbs_solid_model_batch_materials(const SbsSolidModel *model,
    const SbsSolidMaterial *materials, size_t material_count, size_t worlds, size_t threads);
/* Release the model handle. Existing batches remain valid. */
void sbs_solid_model_destroy(SbsSolidModel *model);
void sbs_destroy(SbsHandle *handle);

/* Creation returns NULL and other functions return -1 on error. The same live
   handle may be used by one caller at a time. Buffers must have the indicated
   lengths and remain valid until the call returns. Input buffers are read-only
   during the call, and output buffers require exclusive access until it returns. */
/* Pass SIZE_MAX to reset all worlds. */
int sbs_reset(SbsHandle *handle, size_t world);
/* Apply the ordinary reset to worlds selected by a 0/1 mask in batch order.
   Pass NULL and a zero count to reset all worlds, or one flag per world.
   The full mask is validated before any world is reset. */
int sbs_reset_selected(SbsHandle *handle, const uint8_t *active_worlds, size_t active_world_count);
/* Reset selected rods to rest poses and anchor targets with new materials.
   Use one material per world and either NULL with zero active_world_count
   to select all or one 0/1 flag per world. Unselected rows are ignored.
   The reset clears velocities, axial spin, torques and diagnostics, and
   preserves nodal masses, contact and solver settings, and worker mode.
   Validation errors preserve the entire batch. */
int sbs_rod_reset_materials(SbsHandle *handle, const SbsRodMaterial *materials,
    size_t material_count, const uint8_t *active_worlds, size_t active_world_count);
/* Read one current rod material per world in batch order. */
int sbs_rod_materials(const SbsHandle *handle, SbsRodMaterial *materials, size_t material_count);
/* Reset selected cloth worlds to their rest poses and anchor targets with new
   materials. The arrays use world order and material_count equals world count.
   Use NULL and zero active_world_count to select all, or provide one 0/1 flag
   per world. Unselected material entries are ignored. The selected worlds'
   diagnostics are cleared, and the reset preserves self-contact and worker
   settings. Validation errors preserve the entire batch. */
int sbs_cloth_reset_materials(SbsHandle *handle, const SbsClothMaterial *materials,
    size_t material_count, const uint8_t *active_worlds, size_t active_world_count);
/* Read one current cloth material per world in batch order. */
int sbs_cloth_materials(const SbsHandle *handle, SbsClothMaterial *materials, size_t material_count);
/* Reset selected solid worlds to rest with new materials, clearing velocities,
   held forces and diagnostics. Pass one material row per world. Use NULL and
   zero active_world_count to select all, or pass one 0/1 flag per world.
   Unselected materials are ignored. Validation errors preserve the whole batch. */
int sbs_solid_reset_materials(SbsHandle *handle, const SbsSolidMaterial *materials,
    size_t material_count, const uint8_t *active_worlds, size_t active_world_count);
/* Read one current solid material per world in batch order. */
int sbs_solid_materials(const SbsHandle *handle, SbsSolidMaterial *materials, size_t material_count);
enum {
    SBS_SOLID_ELASTICITY_STVK = 0,
    SBS_SOLID_ELASTICITY_STABLE_NEO_HOOKEAN = 1
};
/* Change selected solids' elastic energy, preserving positions, velocities,
   anchors, held forces and last diagnostics. Select all with NULL and zero
   active_world_count. Invalid arguments leave the entire batch unchanged. */
int sbs_solid_set_elasticity(SbsHandle *handle, uint32_t elasticity,
    const uint8_t *active_worlds, size_t active_world_count);
/* Read one SBS_SOLID_ELASTICITY_* value per world in batch order. */
int sbs_solid_get_elasticity(const SbsHandle *handle, uint32_t *elasticity, size_t world_count);
enum {
    SBS_SOLID_SOLVER_XPBD = 0,
    SBS_SOLID_SOLVER_VBD = 1
};
/* Change selected solids' time-discrete solver while preserving the current state
   and material. VBD requires Stable Neo-Hookean elasticity. Select all with NULL
   and zero active_world_count. Invalid arguments leave the entire batch unchanged. */
int sbs_solid_set_solver(SbsHandle *handle, uint32_t solver,
    const uint8_t *active_worlds, size_t active_world_count);
/* Read one SBS_SOLID_SOLVER_* value per world in batch order. */
int sbs_solid_get_solver(const SbsHandle *handle, uint32_t *solver, size_t world_count);
enum {
    SBS_SOLID_MESH_CONTACT_VERTEX = 0,
    SBS_SOLID_MESH_CONTACT_SURFACE = 1
};
/* Select static mesh contact coverage for subsequent solid steps. Surface
   coverage requires a positive material radius and frictionless mesh fixtures.
   Select all worlds with NULL and zero active_world_count. An invalid switch
   preserves state and the contact mode of every world. */
int sbs_solid_set_mesh_contact(SbsHandle *handle, uint32_t contact,
    const uint8_t *active_worlds, size_t active_world_count);
/* Read one SBS_SOLID_MESH_CONTACT_* value per world in batch order. */
int sbs_solid_get_mesh_contact(const SbsHandle *handle, uint32_t *contact, size_t world_count);
/* Copy state, anchor targets, solver options and last-frame diagnostics for
   all worlds. Restoration requires the original batch. The checkpoint stays
   immutable and reusable. Supply external colliders and actions as usual. */
SbsCheckpoint *sbs_checkpoint_create(const SbsHandle *handle);
int sbs_checkpoint_restore(SbsHandle *handle, const SbsCheckpoint *checkpoint);
/* Restore the selected worlds of the original batch. The mask has one byte
   per world. Use 1 to restore and 0 to leave the world as is. A zero count
   restores all worlds. Validation errors preserve the entire batch. */
int sbs_checkpoint_restore_selected(SbsHandle *handle, const SbsCheckpoint *checkpoint,
    const uint8_t *active_worlds, size_t active_count);
void sbs_checkpoint_destroy(SbsCheckpoint *checkpoint);
/* Reuse batch workers across steps (1), or restore scoped per-call workers
   (0, default). Thread count includes the calling thread. This synchronous
   runtime setting survives resets and checkpoint restoration. Create batches
   in the process that will step and destroy them. */
int sbs_set_persistent_workers(SbsHandle *handle, int32_t enabled);
/* Enable or disable rod self-contact for every world in the batch. Set enabled
   to 1 or 0. Friction must be finite and nonnegative when enabled. */
int sbs_set_rod_self_contact(SbsHandle *handle, int enabled, double friction);
/* Select position-level (1) or velocity-level (0, default) rod mesh friction
   for worlds that have axial rolling disabled. */
int sbs_set_rod_mesh_position_friction(SbsHandle *handle, int enabled);
/* Enable inertial axial rolling in every rod world. The dimensionless inertia
   factor multiplies edge mass times radius squared. Use 0.5 for a solid
   circular cross section. Rolling uses position-level mesh friction.
   Re-enabling preserves spin, and reset zeros spin. */
int sbs_rod_batch_enable_axial_rolling(SbsHandle *handle, double inertia_factor);
/* Read or replace unwrapped angles (rad) and rates (rad/s), in world-major
   rod edge order. Each buffer holds world_count * (vertex_count - 1) doubles.
   Outputs must be disjoint. All worlds must have axial rolling enabled.
   Validation errors leave output buffers and simulation state untouched. */
int sbs_rod_batch_axial_rolling(const SbsHandle *handle,
    double *angles, double *rates, size_t count);
int sbs_rod_batch_set_axial_rolling(SbsHandle *handle,
    const double *angles, const double *rates, size_t count);
/* Apply a held torque in N m to each edge's axial rotation. The positive
   direction is from the start vertex towards the end vertex. Every world must
   have axial rolling enabled. Values are world-major, with vertex_count - 1
   samples per world. For the setter, count 0 clears all torques. Reset clears
   torques in reset worlds. Checkpoints restore held torques. */
int sbs_rod_batch_set_axial_torques_nm(SbsHandle *handle, const double *torques, size_t count);
int sbs_rod_batch_axial_torques_nm(const SbsHandle *handle, double *torques, size_t count);
/* Set the elastic torsional rigidity GJ in N m^2 for every rod world. A finite
   positive value requires axial rolling. Zero disables the torsional spring.
   Changes preserve edge angle and angular velocity. A validation error leaves
   all worlds unchanged. */
int sbs_rod_batch_enable_elastic_torsion(SbsHandle *handle, double torsional_rigidity_nm2);
/* Select the midpoint update (1) or the default backward torsion update (0).
   Every world must have elastic torsion enabled. Preserves the current state
   and applies atomically across the batch. Checkpoints retain this setting. */
int sbs_rod_batch_set_elastic_torsion_midpoint(SbsHandle *handle, int32_t enabled);
/* Read unwrapped elastic twist in radians, ordered by world then interior
   vertex. The count is world_count * (vertex_count - 2). Every world must
   have elastic torsion enabled. An error leaves the output untouched. */
int sbs_rod_batch_elastic_torsion_strains(const SbsHandle *handle,
    double *strains_rad, size_t count);
/* Set enabled to 1 for frictionless self-contact or 0 to disable self-contact
   in every cloth world. */
int sbs_set_cloth_self_contact(SbsHandle *handle, int enabled);
/* Enable cloth self-contact with a finite nonnegative coefficient of friction
   in every world. Zero selects frictionless contact. Validation errors
   preserve the entire batch. Resets and checkpoints retain this setting. */
int sbs_set_cloth_self_contact_friction(SbsHandle *handle, double friction);
/* Use a shared cloth weave chart across the batch. uv_len counts doubles in
   vertex-major (u, v) pairs. Warp follows increasing u at fixed v and uses the
   base stretch compliance. The finite, positive ratio scales the stretch
   compliance of weft, orthogonal to warp in the rest surface. Pass NULL and 0
   to restore the isotropic membrane, with the ratio ignored. Validation errors
   preserve the entire batch. The current dynamic state is preserved. */
int sbs_set_cloth_weave(SbsHandle *handle, const double *uv, size_t uv_len,
    double weft_compliance_ratio);
/* Set shared per-triangle compliance multipliers in authored triangle order.
   scale_count counts doubles, with one finite, positive (stretch, shear) pair
   per triangle. With a weave, the stretch multiplier applies to both axes.
   Pass NULL and 0 to restore unit multipliers if the resulting compliance is
   representable in every world. Validation errors preserve the entire batch.
   This call preserves the current dynamic state. */
int sbs_set_cloth_membrane_scales(SbsHandle *handle, const double *scales, size_t scale_count);
/* Targets are world-major, then in pin order. Pass count 0 to hold targets.
   On a numerical error, healthy worlds may have already advanced. */
int sbs_step(SbsHandle *handle, SbsStepConfig config, const SbsVec3 *targets,
    size_t target_count, const SbsCollider *colliders, size_t collider_count);
/* Try the base frame first. A collapsed or inverted solid can retry the same
   frame from its entry state, doubling substeps up to max_halvings (0 to 8).
   Targets, analytic colliders and held forces apply throughout the frame.
   Pass one 0/1 flag per world, or NULL and zero to select all. Report one row
   per world. On return 0, inspect status for each world's outcome. Rejected
   and skipped worlds preserve state and diagnostics. Attempts counts frame
   trials, and substeps is the last trial's budget. Both are zero if skipped.
   Invalid inputs return -1 before any world advances. */
int sbs_step_solid_adaptive(SbsHandle *handle, SbsStepConfig config, const SbsVec3 *targets,
    size_t target_count, const SbsCollider *colliders, size_t collider_count,
    const uint8_t *active_worlds, size_t active_world_count, size_t max_halvings,
    SbsSolidAdaptiveReport *reports, size_t report_count);
/* Require two consecutive valid budgets from the same entry state. Commit the
   finer trial when the largest nodal position difference is at most the positive,
   finite tolerance in metres. max_halvings is 1 to 8. An inverted trial resets the
   comparison. Each report counts valid comparisons and describes its last trial. */
int sbs_step_solid_adaptive_with_accuracy(SbsHandle *handle, SbsStepConfig config,
    const SbsVec3 *targets, size_t target_count, const SbsCollider *colliders, size_t collider_count,
    const uint8_t *active_worlds, size_t active_world_count, size_t max_halvings,
    double position_tolerance_m, SbsSolidAccuracyReport *reports, size_t report_count);
/* Enable the unilateral signed volume floor (strictly between 0 and 1).
   Zero position_tolerance_m selects the ordinary adaptive acceptance rule.
   A positive tolerance also enables consecutive-frame accuracy comparisons.
   Status and counts describe each world's last attempted budget. */
int sbs_step_solid_adaptive_with_volume_floor(SbsHandle *handle, SbsStepConfig config,
    const SbsVec3 *targets, size_t target_count, const SbsCollider *colliders, size_t collider_count,
    const uint8_t *active_worlds, size_t active_world_count, size_t max_halvings,
    double minimum_volume_ratio, double position_tolerance_m, SbsSolidVolumeReport *reports,
    size_t report_count);
/* Apply a fixed mesh scene to every trial of a solid frame. Mesh compliance and
   surface velocities must be zero. Zero offset_count uses one shared mesh list.
   Otherwise, supply world_count + 1 offsets as in sbs_step_with_world_meshes.
   Zero disables each optional tolerance or floor. Report one row per world.
   Mesh contact that cannot be resolved within a trial can trigger refinement.
   Invalid inputs leave state and output buffers unchanged. */
int sbs_step_solid_adaptive_with_meshes(SbsHandle *handle, SbsStepConfig config,
    const SbsVec3 *targets, size_t target_count, const SbsCollider *colliders, size_t collider_count,
    const SbsMovingMeshInstance *meshes, size_t mesh_count, const size_t *mesh_offsets,
    size_t offset_count, const uint8_t *active_worlds, size_t active_world_count, size_t max_halvings,
    double minimum_volume_ratio, double position_tolerance_m, SbsSolidVolumeReport *reports,
    size_t report_count);
/* The mesh instances apply to all worlds and remain static during this frame.
   Solid worlds accept hard static mesh contact with zero normal compliance.
   Use the identity quaternion {1, 0, 0, 0} for translation only. */
int sbs_step_with_meshes(SbsHandle *handle, SbsStepConfig config, const SbsVec3 *targets,
    size_t target_count, const SbsCollider *colliders, size_t collider_count,
    const SbsMeshInstance *meshes, size_t mesh_count);
/* Contact uses each instance's prescribed surface velocity. Its geometry is
   held at pose during the frame, so callers supply a new pose on later steps.
   Solid worlds require zero surface velocity. */
int sbs_step_with_moving_meshes(SbsHandle *handle, SbsStepConfig config, const SbsVec3 *targets,
    size_t target_count, const SbsCollider *colliders, size_t collider_count,
    const SbsMovingMeshInstance *meshes, size_t mesh_count);
/* Mesh slices are world-major. Supply world_count + 1 nondecreasing offsets,
   starting at 0 and ending at mesh_count. Analytic colliders apply to every world. */
int sbs_step_with_world_meshes(SbsHandle *handle, SbsStepConfig config, const SbsVec3 *targets,
    size_t target_count, const SbsCollider *colliders, size_t collider_count,
    const SbsMovingMeshInstance *meshes, size_t mesh_count, const size_t *offsets, size_t offset_count);
/* One physics substep for a batch of rods. Meshes provide end-of-substep carrier
   poses at the sliders' reference positions and prescribed carrier velocities.
   Each offset array has world_count + 1 entries and delimits its world-major rows.
   A zero-length active_worlds mask selects all worlds. Rejected or skipped worlds
   keep their input state. Statuses 0 and 3 have no candidate force or residual.
   Output buffers must be disjoint from one another and from all inputs.
   A return of -1 leaves the entire batch and all outputs intact. */
int sbs_step_coupled_sliders(SbsHandle *handle, SbsStepConfig config,
    const SbsSliderBatchInput *scene, SbsSliderCouplingOptions options,
    const uint8_t *active_worlds, size_t active_count,
    SbsCoupledSliderResult *slider_results, size_t slider_result_count,
    SbsSliderWorldResult *world_results, size_t world_result_count);
/* One physics substep for a batch of rods. The two offset arrays each have
   world_count + 1 entries and delimit separate world-major mesh and hinge lists.
   A strict rejection leaves that world's rod and hinge states, stored diagnostics,
   and stored reaction ledger at the start of the substep. The reported residual
   and torque describe the rejected candidate. A call returning -1 leaves all
   worlds and output buffers intact. */
int sbs_step_coupled_hinges(SbsHandle *handle, SbsStepConfig config,
    const SbsCoupledInput *scene, SbsCoupledOptions options,
    SbsCoupledHingeResult *hinge_results, size_t hinge_count,
    SbsCoupledWorldResult *world_results, size_t world_count);
/* Optional 0/1 input mask, one byte per world. Count 0 selects every world.
   Skipped worlds preserve their stored state and return the supplied hinge
   states, zero candidate torque and a world result with zero trials. */
int sbs_step_selected_coupled_hinges(SbsHandle *handle, SbsStepConfig config,
    const SbsCoupledInput *scene, SbsCoupledOptions options,
    const uint8_t *active_worlds, size_t active_count,
    SbsCoupledHingeResult *hinge_results, size_t hinge_count,
    SbsCoupledWorldResult *world_results, size_t world_count);
/* Advance up to steps > 0 with config.substeps == 1, holding the supplied
   torques, anchor targets, colliders, and reference mesh poses. Hinged meshes
   are repositioned from their committed angles before each strict attempt.
   A rejection stops only its world and preserves its accepted prefix. The last
   results report the last attempt, with committed hinge states. Mean torque
   covers accepted steps (zero for an empty prefix); total_trials includes the
   rejecting attempt. The selection mask has the same contract as above.
   Each output buffer must be disjoint from the other and from all inputs.
   A return of -1 leaves the batch and both output buffers intact. */
int sbs_step_coupled_hinge_block(SbsHandle *handle, SbsStepConfig config,
    const SbsCoupledInput *scene, SbsCoupledOptions options, size_t steps,
    const uint8_t *active_worlds, size_t active_count,
    SbsCoupledHingeBlockHingeResult *hinge_results, size_t hinge_count,
    SbsCoupledHingeBlockWorldResult *world_results, size_t world_count);
/* Use the previous accepted contact torque to predict the next pose. A zero
   seed count starts the block with a cold solve. Otherwise supply one finite
   torque in N m per world-major hinge. Use each accepted last_result torque
   to continue across blocks with the same hinge ordering. A prediction uses at
   most one extra rod solve, commits only within tolerance, and leaves the full
   cold-solve budget available. total_trials includes prediction evaluations.
   The maximum accepted residual is zero for an empty prefix. Selection,
   accepted-prefix rollback, error atomicity and buffer rules are as above. */
int sbs_step_coupled_hinge_block_with_prediction(SbsHandle *handle, SbsStepConfig config,
    const SbsCoupledInput *scene, SbsCoupledOptions options, size_t steps,
    const uint8_t *active_worlds, size_t active_count,
    const double *previous_contact_torques_nm, size_t previous_torque_count,
    SbsCoupledHingeBlockHingeResult *hinge_results, size_t hinge_count,
    SbsPredictedCoupledHingeBlockWorldResult *world_results, size_t world_count);
/* Held external force in newtons for each rod or cloth vertex, in world XYZ
   axes. forces_len counts doubles, ordered by world, vertex, then XYZ. The
   setter takes one finite vector per vertex and world, or NULL and zero to
   clear all commands. Anchored vertices keep their targets. Reset clears
   forces in reset worlds, and checkpoints restore their held forces. */
int sbs_set_vertex_forces(SbsHandle *handle, const double *forces_xyz, size_t forces_len);
int sbs_get_vertex_forces(const SbsHandle *handle, double *forces_xyz, size_t forces_len);
/* vertex_count is worlds * original vertex count. Use distinct output buffers. */
int sbs_observe(const SbsHandle *handle, SbsVec3 *positions, SbsVec3 *velocities, size_t vertex_count);
int sbs_diagnostics(const SbsHandle *handle, SbsDiagnostics *rows, size_t world_count);
/* Write one row per solid world from its last successful step. A reset clears
   the report and sets min_volume_ratio to one. Errors leave rows untouched. */
int sbs_solid_diagnostics(const SbsHandle *handle, SbsSolidDiagnostics *rows, size_t world_count);
/* XPBD, planes only. Frame-average force on each plane and moment about world
   origin, in world axes. Last accepted frame, reset gives zero rows.
   World-major, collider order. count sums all world counts. */
int sbs_solid_plane_reaction_counts(const SbsHandle *handle, size_t *counts, size_t world_count);
int sbs_solid_plane_reactions(const SbsHandle *handle, SbsPlaneReaction *rows, size_t count);
/* Same units and origin. Sparse, sorted by world, plane and vertex. Query with
   rows=NULL, count=0. Then supply distinct counts and rows buffers, count=sum(counts). */
int sbs_solid_plane_contacts(const SbsHandle *handle, size_t *counts, size_t world_count,
    SbsPlaneContact *rows, size_t count);
/* Current material response, evaluated on demand. Buffers are world-major,
   in input order. Both counts are totals across the batch. Forces include
   pinned vertices and exclude contact, inertia, gravity, damping and applied loads.
   Both output buffers remain untouched on error. */
int sbs_solid_element_count(const SbsHandle *handle, size_t *per_world);
int sbs_solid_elastic_response(const SbsHandle *handle, SbsSolidElementResponse *elements,
    size_t element_count, SbsVec3 *elastic_forces_n, size_t vertex_count);
/* Last successful rod frame. Forces act on the obstacles and moments are about
   each mesh instance's translation, in world axes. Reactions are world-major. */
/* The singular count query requires the same count in every world. */
int sbs_rod_mesh_reaction_count(const SbsHandle *handle, size_t *per_world);
int sbs_rod_mesh_reaction_counts(const SbsHandle *handle, size_t *counts, size_t world_count);
/* count is the sum of the counts across all worlds. */
int sbs_rod_mesh_reactions(const SbsHandle *handle, SbsMeshReaction *rows, size_t count);
/* Signed axial edge forces and XYZ vertex contact forces in newtons, world-major.
   edge_count = worlds * (original vertex count - 1).
   vertex_count = worlds * original vertex count. */
int sbs_rod_forces(const SbsHandle *handle, double *axial, size_t edge_count,
    SbsVec3 *contact, size_t vertex_count);

#ifdef __cplusplus
}
#endif

#endif
