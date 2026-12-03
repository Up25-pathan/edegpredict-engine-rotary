#pragma once
/**
 * @file ContactSolver.cuh
 * @brief Tool-workpiece contact detection and force computation
 * 
 * Key improvements over v3:
 * - Spatial hash acceleration (not O(N×M) brute force)
 * - Proper Coulomb friction (not velocity damping)
 * - Heat generation at contact
 * - ToolCoatingModel integration
 */

#include "Types.h"
#include "CudaUtils.cuh"
#include "SharedSpatialHash.h"
#include "ToolSDF.h"
#include <vector>

namespace edgepredict {

// Forward declarations to break dependency cycles
class MPMSolver;
class FEMSolver;
class ToolCoatingModel;

/**
 * @brief Contact detection configuration
 */
struct ContactConfig {
    double contactRadius = 0.0002;      // Detection radius (m)
    double contactStiffness = 1e7;      // Contact stiffness (N/m)
    double contactDampingRatio = 0.25;  // Normal contact damping ratio
    double frictionCoefficient = 0.3;   // Coulomb friction
    double heatPartition = 0.5;         // Fraction of heat to tool
    double plasticWorkFraction = 0.9;   // Fraction of plastic work converted to heat
    double workpieceShearYield = 378.2e6;  // τ_max = σ_yield/√3 (Pa) — fallback when JC is disabled
    double maxContactPressure = 4.0e9;     // Plastic pressure cap for stress reporting (Pa)
    // Johnson-Cook flow stress for contact shear cap (replaces fixed shearYield when enabled)
    double jc_A = 553.0e6;      // Yield stress (Pa) — AISI 1045 defaults
    double jc_B = 600.0e6;      // Hardening modulus (Pa)
    double jc_n = 0.234;        // Hardening exponent
    double jc_C = 0.013;        // Strain rate sensitivity
    double jc_m = 1.0;          // Thermal softening exponent
    double jc_strainRateRef = 1.0;   // Reference strain rate (1/s)
    double jc_T_ref = 25.0;          // Reference temperature (°C)
    double jc_T_melt = 1520.0;       // Melt temperature (°C)
    bool jcEnabled = true;           // Use per-particle JC flow stress instead of fixed shearYield
    int    engagementRampSteps = 200;      // Gradual force ramp over first N contact steps
    double maxPenetrationFraction = 0.5;   // Max penetration as fraction of contactRadius
    
    // Thermal properties
    double toolSpecificHeat = 200.0;       // J/(kg·K)
    double workSpecificHeat = 475.0;       // J/(kg·K)
    double workPhysicalDensity = 7850.0;   // kg/m^3, used for contact thermal mass
    double toolMeltTemp = 2870.0;          // °C
    double workMeltTemp = 1460.0;          // °C
    double contactHTC = 1.0e5;             // W/m²K (updated each step from CFD/hardening model)
    // Radiation (Item 5)
    double surfaceEmissivity = 0.7;
    double stefanBoltzmann = 5.670374419e-8; // W/m²K⁴
    double ambientTemperature = 25.0;        // °C
    // Phase change (Items 6, 9)
    double toolPhysicalDensity = 14500.0;    // kg/m³ — tungsten carbide
    double latentHeatFusion = 0.0;           // J/kg (0 = disabled, ~280 kJ/kg for carbide)
    double solidusTemp = 0.0;                // °C — mushy zone start (0 = use single melt temp)
    double liquidusTemp = 0.0;               // °C — mushy zone end (0 = use single melt temp)
};

/**
 * @brief Contact event for post-processing
 */
struct ContactEvent {
    int particleIndex;
    int nodeIndex;
    Vec3 position;
    Vec3 normal;
    Vec3 force;
    double penetration;
    double heatGenerated;
};

/**
 * @brief Contact solver for SPH-FEM interaction
 */
class ContactSolver {
public:
    ContactSolver();
    ~ContactSolver();
    
    // Non-copyable
    ContactSolver(const ContactSolver&) = delete;
    ContactSolver& operator=(const ContactSolver&) = delete;
    
    /**
     * @brief Initialize with SPH and FEM solvers
     */
    void initialize(MPMSolver* sph, FEMSolver* fem, const ContactConfig& config);
    
    /**
     * @brief Detect and resolve contacts
     * @param dt Thermal / accumulate time step (heat integration interval)
     * @param dtMicro MPM micro-step (particle velocity integration interval,
     *                used for the friction stiction/impulse caps — Blocker A)
     */
    void resolveContacts(double dt, double dtMicro, bool syncResults = true);
    
    /**
     * @brief Get results
     */
    int getContactCount() const { return m_numContacts; }
    double getHeatGenerated() const { return m_totalHeatGenerated; }
    double getCumulativeHeatGenerated() const { return m_cumulativeHeatGenerated; }
    double getTotalContactForce() const { return m_totalContactForce; }
    double getMaxToolWear() const;
    double getEstimatedContactPressure() const;
    std::vector<ContactEvent> getContactEvents() const;
    void applyCoatingWearToMesh(Mesh& mesh) const;
    
    /**
     * @brief Setters / Getters
     */
    void setConfig(const ContactConfig& config) { m_config = config; }
    const ContactConfig& getConfig() const { return m_config; }
    void setHeatPartition(double hp) { m_config.heatPartition = hp; }
    void setContactHTC(double htc) { m_config.contactHTC = htc; }
    void setToolCoatingModel(ToolCoatingModel* model) { m_toolCoatingModel = model; }

    bool isSDFEnabled() const { return m_sdfEnabled; }
    cudaStream_t getComputeStream() const { return m_computeStream; }
    cudaEvent_t getDoneEvent() const { return m_transferEvent; }

    // SDF-based contact detection (public — called from engine/main)
    bool initSDF(const Mesh& toolMesh);
    void setToolTransform(float centerX, float centerY, float centerZ,
                          float cosAngle, float sinAngle,
                          float angularVelocity,
                          float linearVelX, float linearVelY, float linearVelZ);

    /**
     * @brief Morph the tool SDF geometry based on accumulated wear.
     * Computes worn surface positions by displacing each vertex along its
     * inward normal by the wear depth read from the FEM solver, then
     * rebuilds the GPU SDF texture to reflect the dulled tool shape.
     * @return true if SDF was updated
     */
    bool morphToolSDF();

    /**
     * @brief Morph only cutting-edge regions of the tool SDF (fast path).
     * Updates only vertices in flank face, rake face, cutting edge, margin,
     * and land regions where wear actually occurs. Much faster than full
     * rebuild, can run every ~500 steps vs 5000 for full rebuild.
     * @return true if SDF was updated
     */
    bool morphToolSDFEdgeOnly();

private:
    void launchContactKernel(double dt);
    void transferResults();
    
    // References
    MPMSolver* m_sph = nullptr;
    FEMSolver* m_fem = nullptr;
    ToolCoatingModel* m_toolCoatingModel = nullptr;
    
    ContactConfig m_config;
    
    // Shared spatial hash for O(N×k) contact detection
    SharedSpatialHash m_hash;

    // SDF-based contact detection (replaces hash for primary CD)
    ToolSDF m_sdf;
    bool m_sdfEnabled = false;

    // Tool SDF morphing state (for dynamic tool wear)
    std::vector<Vec3> m_sdfOriginalPositions;  // Rest-pose vertex positions passed to SDF
    std::vector<Triangle> m_sdfTriangles;      // Triangle connectivity for SDF
    std::vector<Vec3> m_sdfVertexNormals;      // Per-vertex averaged face normals

    // Tool spin about Z (rad/s), supplied per-step by the engine. Used by the
    // SDF contact kernel to compute the rigid-body tool surface velocity so
    // slip/friction/heat are evaluated against the rotating tool (F1).
    float m_toolAngularVelocity = 0.0f;

    // Tool linear (feed) velocity, supplied per-step by the engine. Fix 2.2:
    // the SDF slip field must include the translational tool motion, not just
    // the spin term, otherwise the feed component of the relative velocity —
    // and hence friction work/thrust — is missing.
    float m_toolLinearVelX = 0.0f;
    float m_toolLinearVelY = 0.0f;
    float m_toolLinearVelZ = 0.0f;

    // Per-solver CUDA stream for async operations
    cudaStream_t m_computeStream = nullptr;
    cudaEvent_t m_transferEvent = nullptr;
    
    // Results (device)
    int* d_numContacts = nullptr;
    double* d_totalHeat = nullptr;
    double* d_totalForce = nullptr;
    // Tool-side frictional heat + in-contact node count (SDF path parity with
    // the hash path, which writes node.heatAccumulator directly).
    double* d_toolHeat = nullptr;
    int* d_toolHeatNodeCount = nullptr;
    double* d_toolHeatWeightSum = nullptr;
    
    // Results (host)
    int m_numContacts = 0;
    double m_totalHeatGenerated = 0;
    double m_cumulativeHeatGenerated = 0;
    double m_totalContactForce = 0;
    
    // Coating-wear host D2H batching (wear is a long-timescale integral, so a
    // full blocking getNodes() copy every resolve is unnecessary).
    static constexpr int kWearBatchInterval = 20;
    double m_wearDtAccumulator = 0.0;
    
    bool m_isInitialized = false;
    int m_contactAge = 0;  // Steps since first contact — for engagement ramp
    int m_lastContactStep = 0;  // Last step with active contacts — for ramp reset hysteresis
    int m_resolveCallCount = 0;  // Total resolveContacts calls — internal step counter
};

// ============================================================================
// Free function for launching contact kernel (called directly)
// ============================================================================

// ── SDF Contact & Node Update Kernels ──────────────────────────────────

__global__ void xpbdContactSDFKernel(
    MPMParticle* particles, int numParticles,
    cudaTextureObject_t sdfTex,
    float3 gridOrigin, float voxelSize, int3 gridDims,
    float centerX, float centerY, float centerZ,
    float cosAngle, float sinAngle,
    float angularVelocity,
    float linearVelX, float linearVelY, float linearVelZ,
    float contactRadius,
    float friction,
    float heatPartition,
    float contactStiffness,
    float contactDampingRatio,
    float maxPenetration,
    float engagementScale,
    double toolSurfaceTemp,
    double shearYieldStress,
    float dt,
    float dtMicro,
    double workSpecificHeat,
    double workPhysicalDensity,
    double workThermalConductivity,
    double toolSpecificHeat,
    double toolPhysicalDensity,
    double toolThermalConductivity,
    double workMeltTemp,
    double contactHTC,
    bool   jcEnabled,
    double jc_A, double jc_B, double jc_n,
    double jc_C, double jc_m,
    double jc_strainRateRef, double jc_T_ref, double jc_T_melt,
    int* contactCount, double* totalHeat, double* toolHeat, double* totalForce);

/// Mark FEM nodes as inContact when they are within the SDF narrow band.
__global__ void markContactNodesFromSDFKernel(
    FEMNodeGPU* nodes, int numNodes,
    cudaTextureObject_t sdfTex,
    float3 gridOrigin, float voxelSize, int3 gridDims,
    float centerX, float centerY, float centerZ,
    float cosAngle, float sinAngle,
    float angularVelocity,
    float contactRadius,
    float maxContactPressure,
    float workpieceMaxZ,
    const int* d_totalContactCount, const double* d_totalContactForce,
    int* toolHeatNodeCount,
    double* toolHeatWeightSum);

/// Distribute the aggregated tool-side friction heat over the FEM nodes that
/// were marked inContact (SDF path — parity with hash-path node accumulators).
__global__ void distributeToolHeatKernel(
    FEMNodeGPU* nodes, int numNodes,
    const double* d_toolHeat, const int* d_toolHeatNodeCount,
    const double* d_toolHeatWeightSum);

void launchContactInteraction(
    MPMParticle* particles, int numParticles,
    FEMNodeGPU* nodes, int numNodes,
    double contactRadius, double contactStiffness,
    double friction, double heatPartition, double dt,
    double contactHTC = 1.0e5,
    bool   jcEnabled = true,
    double jc_A = 553.0e6, double jc_B = 600.0e6, double jc_n = 0.234,
    double jc_C = 0.013, double jc_m = 1.0,
    double jc_strainRateRef = 1.0, double jc_T_ref = 25.0, double jc_T_melt = 1520.0
);

} // namespace edgepredict
