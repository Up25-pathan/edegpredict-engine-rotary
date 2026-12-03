#pragma once
/**
 * @file MPMSolver.cuh
 * @brief Material Point Method (MPM) solver for workpiece simulation
 */

#include "Types.h"
#include "IPhysicsSolver.h"
#include "CudaUtils.cuh"
#include "AdiabaticShearModel.cuh"
#include "DeviceCoupling.h"
#include <vector>
#include <string>
#include <cuda_runtime.h>

namespace edgepredict {

struct MPMResults {
    double maxStress = 0;
    double maxTemperature = 25.0;
    double totalKineticEnergy = 0;
    double totalInternalEnergy = 0;    // Elastic + plastic work (J)
    int activeParticleCount = 0;
    int chipParticleCount = 0;
    
    MPMResults() = default;
};

struct MPMKernelConfig {
    double dx;              // Grid cell spacing
    double invDx;           // 1.0 / dx
    double dt;
    double youngsModulus;
    double poissonsRatio;
    double yieldStrength;

    // Material properties for thermal evolution
    double density;
    double physicalDensity;
    double specificHeat;
    double taylorQuinney;    // Fraction of plastic work → heat (0.9)
    double meltingPoint;
    double ambientTemp;

    // Johnson-Cook strength model
    double jc_A;             // Yield strength (Pa)
    double jc_B;             // Strain hardening modulus (Pa)
    double jc_n;             // Strain hardening exponent
    double jc_C;             // Strain rate sensitivity
    double jc_m;             // Thermal softening exponent

    // Kinematic hardening (Bauschinger effect)
    double kinematicHardeningModulus;  // Prager-Ziegler kinematic hardening modulus (Pa)

    // Johnson-Cook failure / damage model
    double jc_D1, jc_D2, jc_D3, jc_D4, jc_D5;
    double damageThreshold;
    double referenceStrainRate;

    // LOD (Level of Detail) zoning
    double lodActiveRadius;  // Full physics radius (m)
    double lodNearRadius;    // Reduced physics radius (m)

    // Artificial linear BULK (dilational) viscosity coefficient. Damps the
    // grid-scale checkerboard/ringing modes that explode the field on contact:
    // sigma_damp = -coef * rho*c*dx * div(v), added to the mean stress that
    // feeds the P2G internal force. It acts ONLY on volumetric noise (breathing
    // modes), vanishing for rigid motion and simple shear, so cutting forces
    // are essentially unaffected.
    double linearViscosityCoef;

    MPMKernelConfig()
        : dx(0.001), invDx(1000.0), dt(1e-6),
          youngsModulus(200e9), poissonsRatio(0.3), yieldStrength(500e6),
          density(7850.0), physicalDensity(7850.0), specificHeat(475.0), taylorQuinney(0.9),
          meltingPoint(1500.0), ambientTemp(25.0),
          jc_A(595e6), jc_B(580e6), jc_n(0.133), jc_C(0.023), jc_m(1.03),
          kinematicHardeningModulus(0.0),  // 0 = isotropic only (no Bauschinger)
          jc_D1(0.06), jc_D2(3.31), jc_D3(-1.96), jc_D4(0.018), jc_D5(0.58),
          damageThreshold(1.0), referenceStrainRate(1.0),
          lodActiveRadius(0.006), lodNearRadius(0.025), linearViscosityCoef(0.12) {}
};

class MPMSolver : public IPhysicsSolver, 
                  public IMetricsProvider,
                  public IThermalCoupling {
public:
    MPMSolver();
    ~MPMSolver() override;
    
    // Non-copyable
    MPMSolver(const MPMSolver&) = delete;
    MPMSolver& operator=(const MPMSolver&) = delete;
    
    // Tool collision
    void setToolNodes(FEMNodeGPU* nodes, int numNodes) {
        d_toolNodes = nodes;
        m_numToolNodes = numNodes;
    }

    // Tool lateral envelope (radius around the tool axis) used to confine chip
    // separation to the tool's swept footprint. Set from the FEM tool mesh bounds.
    void setToolRadiusMax(double radius) { m_toolRadiusMax = fmax(radius, 1e-4); }
    double getToolRadiusMax() const { return m_toolRadiusMax; }

    /**
     * @brief Begin interpolated tool motion for sub-cycling.
     * Saves a snapshot of start positions and allocates internal interpolation buffer.
     * Must be called BEFORE the full macro-step transform is applied to the FEM mesh.
     */
    void beginInterpolatedToolMotion(FEMNodeGPU* femNodes, int numNodes);

    /**
     * @brief Interpolate tool node positions for a micro-step and point d_toolNodes at the result.
     * @param femNodes Current (end-of-macro-step) FEM node positions on GPU
     * @param alpha Interpolation factor [0,1]: 0 = start, 1 = end
     */
    void interpolateToolForSubStep(FEMNodeGPU* femNodes, double alpha);

    /**
     * @brief End interpolated tool motion; point d_toolNodes back to original FEM nodes.
     */
    void endInterpolatedToolMotion(FEMNodeGPU* femNodes);

    // Getters for analytics
    cudaStream_t getComputeStream() const { return m_computeStream; }
    MPMGridNode* getGridDevicePtr() const { return d_grid; }
    int getNumGridNodes() const { return m_numGridNodes; }
    int3 getGridDimensions() const { return make_int3(m_gridDimX, m_gridDimY, m_gridDimZ); }
    const MPMKernelConfig& getKernelConfig() const { return m_config; }
    const Vec3& getDomainMin() const { return m_domainMin; }

    // IPhysicsSolver interface
    std::string getName() const override { return "MPMSolver"; }
    bool initialize(const Config& config) override;
    void step(double dt) override;
    double getStableTimeStep() const override;
    double getCurrentTime() const override { return m_currentTime; }
    bool isInitialized() const override { return m_isInitialized; }
    void reset() override;
    void getBounds(double& minX, double& minY, double& minZ, 
                   double& maxX, double& maxY, double& maxZ) const override;
    
    int getNodeCount() const override { return m_numGridNodes; }
    int getParticleCount() const override { return m_numParticles; }
    
    // IMetricsProvider interface
    double getMaxStress() const override { return m_maxStress; }
    double getMaxTemperature() const override { return m_maxTemperature; }
    double getTotalKineticEnergy() const override { return m_kineticEnergy; }
    double getTotalInternalEnergy() const override { return m_internalEnergy; }
    void syncMetrics() override;
    
    // IThermalCoupling interface
    void applyHeatFlux(double x, double y, double z, double heatFlux) override;
    double getTemperatureAt(double x, double y, double z) const override;
    void setParticleTemperatures(const double* temperatures, int count) override;

    void initializeParticleBox(const Vec3& minBounds, const Vec3& maxBounds, double spacing);
    void initializeCylindricalWorkpiece(const Vec3& center, double radius, double length, double spacing, int axis = 2);

    std::vector<MPMParticle> getParticles();
    MPMParticle* getDeviceParticles() { return d_particles; }
    MPMGridNode* getDeviceGrid() { return d_grid; }

    // Device-side coupling point array (for thermal coupling with CFD without PCIe round-trips)
    CouplingPoint* getDeviceCouplingPoints() { return d_couplingPoints; }
    void syncCouplingPoints();
    
    void setToolPosition(const Vec3& pos) { m_toolPosition = pos; }
    Vec3 getToolPosition() const { return m_toolPosition; }
    void applyExternalForce(const Vec3& center, double radius, const Vec3& force);
    void cutParticles(const Vec3& planeNormal, double planeDist);
    void resetExternalForces();
    void updateResults();
    void setLODEnabled(bool enabled) { m_lodEnabled = enabled; }
    
    // Adaptive Mass Scaling (AMS)
    void setDynamicMassScaling(double factor);

    // Frequency-domain AMS helpers
    double getHighestFrequency() const;        // Estimate highest eigenfrequency (Hz) from CFL
    double getWaveSpeed() const;               // Current wave speed (m/s) from scaled density
    double getPhysicalWaveSpeed() const;       // Wave speed from physical (unscaled) density
    void setAdaptiveCFL(double cfl) { m_adaptiveCFL = fmax(cfl, 0.01); }
    double getAdaptiveCFL() const { return m_adaptiveCFL; }

    double getSmoothingRadius() const { return m_config.dx * 1.5; }

    std::vector<MPMParticle>& getHostParticles() { return h_particles; }
    void updateParticlesFromHost() { copyToDevice(); }
    int getMeltingParticleCount(double meltingPoint);
    double getAvgSurfaceTemp();

    /// Set SDF contact parameters for grid-level Signorini contact enforcement.
    void setSDFContactParams(cudaTextureObject_t sdfTex,
                             float3 gridOrigin, float voxelSize, int3 gridDims,
                             float centerX, float centerY, float centerZ,
                             float cosAngle, float sinAngle,
                             float angularVelocity,
                             float linearVelX, float linearVelY, float linearVelZ,
                             bool enabled) {
        m_sdfTex = sdfTex;
        m_sdfGridOrigin = gridOrigin;
        m_sdfVoxelSize = voxelSize;
        m_sdfGridDims = gridDims;
        m_sdfCenterX = centerX; m_sdfCenterY = centerY; m_sdfCenterZ = centerZ;
        m_sdfCosAngle = cosAngle; m_sdfSinAngle = sinAngle;
        m_sdfAngularVelocity = angularVelocity;
        m_sdfLinearVelX = linearVelX; m_sdfLinearVelY = linearVelY; m_sdfLinearVelZ = linearVelZ;
        m_sdfContactEnabled = enabled;
    }

    // MPM Core Steps
    void resetGrid();
    void p2g();
    void updateGrid(double dt);
    void g2p(double dt);
    
private:
    void allocateMemory(int particleCapacity, int gridCapacity);
    void freeMemory();
    void copyToDevice();
    void copyFromDevice();
    
    // Configuration
    const Config* m_mainConfig = nullptr;
    MPMKernelConfig m_config;
    int m_maxParticles = 5000000;
    int m_numParticles = 0;

    // P13: Bounds-reset seeds must live at a stable address for the lifetime of
    // the object. They were local (stack) arrays in step(), yet their address is
    // captured by cudaGraphInstantiate and re-read on every graph replay — a
    // use-after-free / garbage-seed bug as soon as step() returned. These are
    // constant seeds (reset the GPU running-min/max each launch), so members set
    // once in initialize() are correct and safe.
    double m_boundsSeedMin[3] = { 0.0, 0.0, 0.0 };
    double m_boundsSeedMax[3] = { 0.0, 0.0, 0.0 };
    
    int m_gridDimX, m_gridDimY, m_gridDimZ;
    int m_numGridNodes = 0;
    
    // GPU pointers
    MPMParticle* d_particles = nullptr;
    MPMGridNode* d_grid = nullptr;
    CouplingPoint* d_couplingPoints = nullptr;
    // Persistent reduction buffers (allocated once, avoids cudaMalloc in hot loop)
    double* d_redMaxStress = nullptr;
    double* d_redMaxTemp = nullptr;
    double* d_redKinEnergy = nullptr;
    double* d_redIntEnergy = nullptr;
    
    // Tool
    FEMNodeGPU* d_toolNodes = nullptr;
    int m_numToolNodes = 0;

    // Interpolated tool motion for sub-cycling
    FEMNodeGPU* d_startToolNodes = nullptr;   // snapshot at beginning of macro-step
    FEMNodeGPU* d_interpToolNodes = nullptr;  // blended output buffer
    
    // Device-side counts for particle status queries
    int* d_meltCount = nullptr;
    int* d_activeCount = nullptr;
    int* d_chipCount = nullptr;
    double* d_sumTemp = nullptr;
    int* d_surfaceCount = nullptr;

    // Host data (pinned for fast transfer)
    MPMParticle* h_pinnedParticles = nullptr;
    std::vector<MPMParticle> h_particles;
    
    Vec3 m_domainMin;
    Vec3 m_domainMax;
    Vec3 m_particleMin;
    Vec3 m_particleMax;
    Vec3 m_workpieceMin;
    Vec3 m_workpieceMax;
    
    // Simulation state
    bool m_isInitialized = false;
    double m_currentTime = 0.0;
    int m_currentStep = 0;
    Vec3 m_toolPosition;
    double m_toolRadiusMax = 0.008;  // default 8 mm; overridden from FEM tool bounds in main.cpp
    bool m_lodEnabled = true;

    // Fixture / viscoelastic damping boundary parameters
    double m_fixtureThickness = 0.002;
    double m_fixtureDampingCoeff = 1e7;

    MPMResults m_results;
    double m_maxStress = 0;
    double m_maxTemperature = 25.0;
    double m_kineticEnergy = 0;
    double m_internalEnergy = 0;
    
    // Device-side bounds storage (atomic min/max update)
    double* d_boundsMin = nullptr;  // 3 doubles: x, y, z
    double* d_boundsMax = nullptr;  // 3 doubles: x, y, z

    // Device-side tool position (double3) for LOD classification.
    // Written via cudaMemcpyAsync each sub-step so the captured CUDA graph
    // kernel reads the current position instead of the record-time value.
    Vec3* d_toolPos = nullptr;
    double* d_amsFactor = nullptr;
    
    AdiabaticShearModel m_adiabaticShearModel;
    cudaStream_t m_computeStream = nullptr;

    // Frequency-domain AMS: adaptive CFL
    double m_adaptiveCFL = 0.2;

    // Mass scaling factor for CFL (NOT applied to physics density)
    // Only used in getStableTimeStep(): rho_cfl = physicalDensity * m_amsMassScalingFactor
    double m_amsMassScalingFactor = 1.0;

    // CUDA Graph for sub-cycling: record once, replay N times per macro-step
    cudaGraphExec_t m_stepGraphExec = nullptr;
    bool m_stepGraphRecorded = false;
    double m_lastGraphDt = 0.0;

    // Section 4.1: Grid-Level Signorini-Coulomb Contact parameters
    cudaTextureObject_t m_sdfTex = 0;
    float3 m_sdfGridOrigin = make_float3(0,0,0);
    float m_sdfVoxelSize = 0.0f;
    int3 m_sdfGridDims = make_int3(0,0,0);
    float m_sdfCenterX = 0.0f, m_sdfCenterY = 0.0f, m_sdfCenterZ = 0.0f;
    float m_sdfCosAngle = 1.0f, m_sdfSinAngle = 0.0f;
    float m_sdfAngularVelocity = 0.0f;
    float m_sdfLinearVelX = 0.0f, m_sdfLinearVelY = 0.0f, m_sdfLinearVelZ = 0.0f;
    bool m_sdfContactEnabled = false;
};

// ============================================================================
// New Kernel Declarations
// ============================================================================

/**
 * @brief Performs geometric chip separation and chip fracture.
 * ACTIVE particles below the cutting edge within the tool's lateral footprint
 * with sufficient damage are promoted to CHIP.
 * CHIP particles with high damage get a velocity perturbation for realistic fracture.
 */
__global__ void chipFractureAndSeparationKernel(MPMParticle* particles, int numParticles,
    double toolTipZ, double toolCenterX, double toolCenterY, double toolRadiusMax,
    double cellSize, double damageThreshold, double minSeparationDamage);

/**
 * @brief Apply external body force to particles within a radius of center.
 *        Force is distributed with linear falloff: w = 1 - d/R.
 *        Stored in particle's ext_f fields, consumed by p2gKernel.
 */
__global__ void applyExternalForceKernel(MPMParticle* particles, int numParticles,
    Vec3 center, double radius, Vec3 force);

/**
 * @brief Cut/remove particles on one side of a plane.
 *        Particles where planeNormal · pos > planeDist are set to INACTIVE.
 */
__global__ void cutParticlesKernel(MPMParticle* particles, int numParticles,
    Vec3 planeNormal, double planeDist);

/**
 * @brief Classify particles into LOD zones based on distance from tool.
 *        ACTIVE = near tool (full physics)
 *        NEAR   = medium distance (reduced frequency)
 *        FAR    = far from tool (kinematic only)
 */
__global__ void lodClassifyKernel(MPMParticle* particles, int numParticles,
    const Vec3* toolPos, double activeRadius, double nearRadius);

/**
 * @brief Reset external force fields to zero (called at end of each step).
 */
__global__ void resetExternalForceKernel(MPMParticle* particles, int numParticles);

/**
 * @brief Update particle bounds (min/max) via atomic CAS operations.
 *        Used for air-gap detection and logging.
 */
__global__ void updateParticleBoundsKernel(MPMParticle* particles, int numParticles,
    double* minX, double* minY, double* minZ,
    double* maxX, double* maxY, double* maxZ);

/**
 * @brief Compute aggregate stats (max stress, max temp, kinetic energy, internal energy) from particles.
 */
__global__ void computeParticleStatsKernel(MPMParticle* particles, int numParticles,
    double* maxStress, double* maxTemp, double* kinEnergy, double* intEnergy);

__global__ void countMeltingParticlesKernel(MPMParticle* particles, int numParticles,
    double meltingPoint, int* count);

__global__ void countParticleStatusKernel(MPMParticle* particles, int numParticles,
    int* activeCount, int* chipCount);

__global__ void avgSurfaceTempKernel(MPMParticle* particles, int numParticles,
    double* sumTemp, int* count);

/**
 * @brief Linearly interpolate tool node positions for sub-cycling.
 * out[i] = start[i] + alpha * (end[i] - start[i])
 * Only interpolates position (x,y,z) and original position (ox,oy,oz).
 * Velocities remain unchanged (rigid body velocity is constant across macro-step).
 */
__global__ void interpolateToolNodesKernel(FEMNodeGPU* out, const FEMNodeGPU* start,
    const FEMNodeGPU* end, int numNodes, double alpha);

/**
 * @brief Apply viscoelastic damping and Dirichlet boundary conditions in the
 *        fixture zone (bottom N grid layers).
 *
 * Bottommost grid layer (gz == 0): hard-zero velocity (Dirichlet BC → rigid vise jaw).
 * Layers above (gz >= 1, within fixtureThickness): quadratic-tapered velocity damping
 * that smoothly absorbs stress waves before they reach the rigid boundary.
 *
 * Call after updateGridKernel, before g2pKernel.
 */
__global__ void applyFixtureBCKernel(MPMGridNode* grid, int3 dims,
    double domainMinZ, double dx, double fixtureThickness,
    double dampingCoeff, double dt);

/**
 * @brief Synchronise MPM particle (x,y,z,temperature) into a CouplingPoint array
 *        for device-side thermal coupling with CFD — eliminates PCIe round-trips.
 */
__global__ void syncMPMCouplingPointsKernel(
    const MPMParticle* particles, CouplingPoint* out, int numParticles);

/**
 * @brief Grid-Level Signorini-Coulomb Nitsche Contact (Section 4.1).
 *
 * Replaces ad-hoc XPBD particle teleportation with grid-level contact
 * enforcement. Samples the rotating tool SDF at each grid node; if the node
 * is inside the tool (sdf < 0), projects the grid velocity to remove the
 * normal component (Signorini non-penetration) while preserving tangential
 * slip (Coulomb friction). Particles are then advected by the corrected grid
 * velocity in g2pKernel, keeping F_p and x_p 100% kinematically compatible
 * — completely eliminating particle bunching and contact explosions.
 *
 * Call after updateGridKernel, before g2pKernel.
 */
__global__ void gridContactSignoriniKernel(
    MPMGridNode* grid, int numNodes,
    int3 dimensions, Vec3 domainMin, double dx,
    cudaTextureObject_t sdfTex,
    float3 gridOrigin, float voxelSize, int3 gridDims,
    float centerX, float centerY, float centerZ,
    float cosAngle, float sinAngle,
    float angularVelocity,
    float linearVelX, float linearVelY, float linearVelZ,
    double dt);

} // namespace edgepredict
