/*  Lattice Boltzmann sample, written in C++, using the OpenLB
 *  library
 *
 *  Copyright (C) 2023 Stephan Simonis, Mathias J. Krause, Patrick Nathan,
 *                     Alejandro C. Barreto, Marc Haußmann, Liam Sauterleute
 *  E-mail contact: info@openlb.net
 *  The most recent release of OpenLB can be downloaded at
 *  <http://www.openlb.net/>
 *
 *  This program is free software; you can redistribute it and/or
 *  modify it under the terms of the GNU General Public License
 *  as published by the Free Software Foundation; either version 2
 *  of the License, or (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public
 *  License along with this program; if not, write to the Free
 *  Software Foundation, Inc., 51 Franklin Street, Fifth Floor,
 *  Boston, MA  02110-1301, USA.
 */

/* tgv3d.cpp:
 * The Taylor-Green-Vortex (TGV) is one of the simplest configuration,
 * where you can investigate the generation of small structures and the resulting turbulence.
 * The 2pi periodic box domain and the single mode initial conditions contribute to the simplicity.
 * In consequence, the TGV is a common benchmark case for
 * Direct Numerical Simulations (DNS) and Large Eddy Simulations (LES).
 *
 * This example shows the usage and the effects of different subgrid scale turbulence models.
 * The collision scheme is selected at compile time, see CollisionModel below.
 * The molecular dissipation rate, the eddy dissipation rate and
 * the effective dissipation rate are calculated and plotted over the simulation time.
 * This results can be compared with a published DNS solution, e.g.
 * Brachet, Marc E., et al. "Small-scale structure of the Taylor–Green vortex."
 * Journal of Fluid Mechanics 130 (1983): 411-452.
 */

#include <olb.h>

using namespace olb;
using namespace olb::names;
using namespace olb::descriptors;
using namespace olb::graphics;

// === Step 1: Declarations ===

/// Collision schemes and turbulence models that can be run by this example
enum class CollisionModel {
  Smagorinsky,                  ///< BGK with Smagorinsky model
  ShearSmagorinsky,             ///< BGK with shear-improved Smagorinsky model
  ConsistentStrainSmagorinsky,  ///< BGK with consistent strain Smagorinsky model
  Krause,                       ///< BGK with Krause's LES model
  WALE,                         ///< BGK with WALE model
  BGK,                          ///< BGK without turbulence model (DNS)
  RLB,                          ///< Regularized LB without turbulence model
  KBC,                          ///< KBC without turbulence model
  MRT,                          ///< MRT without turbulence model
  SmagorinskyMRT,               ///< MRT with Smagorinsky model
  CUM                           ///< Cumulant without turbulence model
};

/// Choose the collision model by changing the default below or by passing
/// e.g. -DCOLLISION_MODEL=WALE to the compiler
#ifndef COLLISION_MODEL
#define COLLISION_MODEL Smagorinsky
#endif
#if defined(_SMAGORINSKY) || defined(RLB) || defined(WALE) || defined(ConsistentStrainSmagorinsky) \
 || defined(ShearSmagorinsky) || defined(Krause) || defined(DNS) || defined(KBC)
#error "The model switches of this example were replaced by COLLISION_MODEL, e.g. -DCOLLISION_MODEL=WALE"
#endif
constexpr CollisionModel collisionModel = CollisionModel::COLLISION_MODEL;

/// Descriptor and dynamics of a collision model
/**
 * \tparam DESCRIPTOR_        Descriptor required by the dynamics
 * \tparam DYNAMICS_          Dynamics used in the bulk of the domain
 * \tparam VELOCITY_GRADIENT  Dynamics reads the velocity gradient from VELO_GRAD
 **/
template <typename DESCRIPTOR_,
          template <typename...> typename DYNAMICS_,
          bool VELOCITY_GRADIENT = false>
struct ModelConfig {
  using descriptor_t = DESCRIPTOR_;
  template <typename T, typename DESCRIPTOR>
  using dynamics_t = DYNAMICS_<T,DESCRIPTOR>;
  static constexpr bool velocityGradient = VELOCITY_GRADIENT;
};

template <CollisionModel MODEL>
struct ModelTraits;

template <> struct ModelTraits<CollisionModel::Smagorinsky>
  : ModelConfig<descriptors::D3Q19<>, SmagorinskyBGKdynamics> { };
template <> struct ModelTraits<CollisionModel::ShearSmagorinsky>
  : ModelConfig<descriptors::D3Q19<>, ShearSmagorinskyBGKdynamics> { };
template <> struct ModelTraits<CollisionModel::ConsistentStrainSmagorinsky>
  : ModelConfig<descriptors::D3Q19<>, ConStrainSmagorinskyBGKdynamics> { };
template <> struct ModelTraits<CollisionModel::Krause>
  : ModelConfig<descriptors::D3Q19<>, KrauseBGKdynamics> { };
template <> struct ModelTraits<CollisionModel::WALE>
  : ModelConfig<descriptors::D3Q19<>, WALEBGKdynamics, true> { };
template <> struct ModelTraits<CollisionModel::BGK>
  : ModelConfig<descriptors::D3Q19<>, BGKdynamics> { };
template <> struct ModelTraits<CollisionModel::RLB>
  : ModelConfig<descriptors::D3Q19<>, RLBdynamics> { };
template <> struct ModelTraits<CollisionModel::KBC>
  : ModelConfig<descriptors::D3Q19<>, KBCdynamics> { };
template <> struct ModelTraits<CollisionModel::MRT>
  : ModelConfig<descriptors::D3Q19<descriptors::tag::MRT>, MRTdynamics> { };
template <> struct ModelTraits<CollisionModel::SmagorinskyMRT>
  : ModelConfig<descriptors::D3Q19<descriptors::tag::MRT>, SmagorinskyMRTdynamics> { };
template <> struct ModelTraits<CollisionModel::CUM>
  : ModelConfig<descriptors::D3Q27<descriptors::tag::CUM>, CUMdynamics> { };

using Model = ModelTraits<collisionModel>;

template <typename T, typename DESCRIPTOR>
using BulkDynamics = Model::dynamics_t<T,DESCRIPTOR>;

/// True if the dynamics applies a Smagorinsky-type constant (LES models)
template <typename DYNAMICS>
constexpr bool hasSmagorinskyConstant = DYNAMICS::parameters::template contains<collision::LES::SMAGORINSKY>();

using MyCase = Case<
  NavierStokes, Lattice<FLOATING_POINT_TYPE, Model::descriptor_t>
>;

#define finiteDiff //for N<256

bool plotDNS = true;      //available for Re=800, Re=1600, Re=3000 (maxPhysT<=10)

template <typename T, typename _DESCRIPTOR>
class Tgv3D : public AnalyticalF3D<T,T> {

protected:
  T u0;

// initial solution of the TGV
public:
  Tgv3D(const T initVelocity) : AnalyticalF3D<T,T>(3)
  {
    u0 = initVelocity;
  };

  bool operator()(T output[], const T input[]) override
  {
    const T x = input[0];
    const T y = input[1];
    const T z = input[2];

    output[0] = u0 * util::sin(x) * util::cos(y) * util::cos(z);
    output[1] = -u0 * util::cos(x) * util::sin(y) * util::cos(z);
    output[2] = 0;

    return true;
  };
};


Mesh<MyCase::value_t,MyCase::d> createMesh(MyCase::ParametersD& parameters) {
  using T = MyCase::value_t;

  const T N = parameters.get<parameters::RESOLUTION>();
  const T physDeltaX = 1./int(std::nearbyint(N/(2*std::numbers::pi_v<T>)));

  //Mesh<T,MyCase::d> mesh(0, physDeltaX, N, noOfCuboids);
  Mesh<T,MyCase::d> mesh(0, physDeltaX, N, singleton::mpi().getSize());
  mesh.getCuboidDecomposition().setPeriodicity({true, true, true});
  mesh.setOverlap(parameters.get<parameters::OVERLAP>());
  return mesh;
}

void prepareGeometry(MyCase& myCase) {
  auto& geometry = myCase.getGeometry();

  /// Set material numbers
  geometry.rename(0,1);

  geometry.communicate();
  geometry.clean();
  geometry.innerClean();
  geometry.checkForErrors();
  geometry.getStatistics().print();
}

void prepareLattice(MyCase& myCase) {
  using T = MyCase::value_t;
  using DESCRIPTOR = MyCase::descriptor_t;

  auto& parameters = myCase.getParameters();
 auto& lattice = myCase.getLattice(NavierStokes{});

  const T N = parameters.get<parameters::RESOLUTION>();
  const T Re = parameters.get<parameters::REYNOLDS>();
  const T smagoConst = parameters.get<parameters::SMAGORINSKY>();

  // Set up a unit converter with the characteristic physical units
  myCase.getLattice(NavierStokes{}).setUnitConverter<UnitConverterFromResolutionAndRelaxationTime<T,DESCRIPTOR>>(
    int(std::nearbyint(N/(2*std::numbers::pi_v<T>))),        // resolution: number of voxels per charPhysL
    0.507639, // latticeRelaxationTime: relaxation time, have to be greater than 0.5!
    1,        // charPhysLength: reference length of simulation geometry
    1,        // charPhysVelocity: maximal/highest expected velocity during simulation in __m / s__
    1./Re,    // physViscosity: physical kinematic viscosity in __m^2 / s__
    1.0       // physDensity: physical density in __kg / m^3__
  );
  lattice.getUnitConverter().print();
  lattice.getUnitConverter().write("tgv3d");

  dynamics::set<BulkDynamics<T,DESCRIPTOR>>(lattice, myCase.getGeometry(), 1);

  if constexpr (hasSmagorinskyConstant<BulkDynamics<T,DESCRIPTOR>>) {
    lattice.setParameter<collision::LES::SMAGORINSKY>(smagoConst);
  }

  lattice.setParameter<descriptors::OMEGA>(lattice.getUnitConverter().getLatticeRelaxationFrequency());
}


void setInitialValues(MyCase& myCase) {
  using T = MyCase::value_t;
  using DESCRIPTOR = MyCase::descriptor_t;

  auto& lattice = myCase.getLattice(NavierStokes{});

  /// Initialize density to one everywhere
  AnalyticalConst3D<T,T> rho(1);
  Tgv3D<T,DESCRIPTOR> uSol(lattice.getUnitConverter().getCharPhysVelocity());

  /// Initialize populations to equilibrium state
  auto domain = myCase.getGeometry().getMaterialIndicator(1);
  momenta::setDensity(lattice, domain, rho);
  momenta::setVelocity(lattice, domain, uSol);

  lattice.initialize();
}

/// Update boundary values at times (and external fields, if they exist)
void setTemporalValues(MyCase& myCase,
                       std::size_t iT)
{
  // Nothing to do here, because simulation does not depend on time
}

// Interpolate the data points to the output interval
std::vector<std::vector<MyCase::value_t>> getDNSValues(MyCase& myCase)
{
  using T = MyCase::value_t;

  auto& parameters = myCase.getParameters();

  std::string file_name;
  std::vector<std::vector<T>> values_DNS;

  //Brachet, Marc E., et al. "Small-scale structure of the Taylor–Green vortex." Journal of Fluid Mechanics 130 (1983): 411-452; Figure 7
  const T Re = parameters.get<parameters::REYNOLDS>();
  const T maxPhysT = parameters.get<parameters::PHYS_MAX_T>();
  const T vtkSave = maxPhysT / 40.;
  if (util::abs(Re - 800.0) < std::numeric_limits<T>::epsilon() && maxPhysT <= 10.0 + std::numeric_limits<T>::epsilon()) {
    file_name= "Re800_Brachet.inp";
  }
  else if (util::abs(Re - 1600.0) < std::numeric_limits<T>::epsilon() && maxPhysT <= 10.0 + std::numeric_limits<T>::epsilon()) {
    file_name = "Re1600_Brachet.inp";
  }
  else if (util::abs(Re - 3000.0) < std::numeric_limits<T>::epsilon() && maxPhysT <= 10.0 + std::numeric_limits<T>::epsilon()) {
    file_name = "Re3000_Brachet.inp";
  }
  else {
    std::cout<<"Reynolds number not supported or maxPhysT>10: DNS plot will be disabled"<<std::endl;
    plotDNS = false;
  }
  std::ifstream data(file_name);
  std::string line;
  std::vector<std::vector<T>> parsedDat;
  while (std::getline(data, line)) {
    std::stringstream lineStream(line);
    std::string cell;
    std::vector<T> parsedRow;
    while (std::getline(lineStream, cell, ' ')) {
      parsedRow.push_back(atof(cell.c_str()));

    }
    if (parsedDat.size() > 0 && parsedRow.size() > 1) {
      parsedRow.push_back((parsedRow[1] - parsedDat[parsedDat.size() - 1][1]) / (parsedRow[0] - parsedDat[parsedDat.size()-1][0]));
      parsedRow.push_back(parsedDat[parsedDat.size()-1][1] - parsedRow[2] * parsedDat[parsedDat.size()-1][0]);
    }
    parsedDat.push_back(parsedRow);
  }

  int steps = maxPhysT / vtkSave + 1.5;
  for (int i=0; i < steps; i++) {
    std::vector<T> inValues_temp;
    inValues_temp.push_back(i * vtkSave);
    if (inValues_temp[0] < parsedDat[0][0]) {
      inValues_temp.push_back(parsedDat[1][2] * inValues_temp[0] + parsedDat[1][3]);
    }
    else if (inValues_temp[0] > parsedDat[parsedDat.size()-1][0]) {
      inValues_temp.push_back(parsedDat[parsedDat.size()-1][2] * inValues_temp[0] +
                              parsedDat[parsedDat.size()-1][3]);
    }
    else {
      for (size_t j=0; j < parsedDat.size()-1; j++)  {
        if (inValues_temp[0] > parsedDat[j][0] && inValues_temp[0] < parsedDat[j+1][0]) {
          inValues_temp.push_back(parsedDat[j+1][2] * inValues_temp[0] + parsedDat[j+1][3]);
        }
      }
    }
    values_DNS.push_back(inValues_temp);
  }
  return values_DNS;
}


/// Compute simulation results at times
void getResults(MyCase& myCase,
                util::Timer<MyCase::value_t>& timer,
                std::size_t iT)
{
  /// Write vtk plots every 0.3 seconds (of phys. simulation time)
  using T = MyCase::value_t;
  using DESCRIPTOR = MyCase::descriptor_t;

  auto& parameters = myCase.getParameters();
  auto& lattice = myCase.getLattice(NavierStokes{});
  auto& geometry = myCase.getGeometry();
  auto& converter = lattice.getUnitConverter();

  const T maxPhysT = parameters.get<parameters::PHYS_MAX_T>();
  const std::size_t iTlog = converter.getLatticeTime(maxPhysT/40.);
  const std::size_t iTvtk = converter.getLatticeTime(maxPhysT/40.);

  SuperVTMwriter3D<T> vtmWriter("tgv3d");

  if (iT == 0) {
    // Writes the geometry, cuboid no. and rank no. as vti file for visualization
    SuperLatticeCuboid3D<T, DESCRIPTOR> cuboid(lattice);
    SuperLatticeRank3D<T, DESCRIPTOR> rank(lattice);
    geometry.rename(0,2);
    vtmWriter.write(cuboid);
    vtmWriter.write(rank);
    vtmWriter.createMasterFile();
  }


  // Writes the VTK files
  if (iT%iTvtk == 0 && iT >= 0) {
    lattice.setProcessingContext(ProcessingContext::Evaluation);

    SuperLatticePhysVelocity3D velocity(lattice, converter);
    SuperLatticePhysPressure3D pressure(lattice, converter);
    vtmWriter.addFunctor(velocity);
    vtmWriter.addFunctor(pressure);

    vtmWriter.write(iT);
  }



  /// Print some (numerical and computational) statistics
  if (iT%iTlog == 0) {
    timer.print(iT);
    lattice.getStatistics().print(iT, converter.getPhysTime(iT));
  }

}

/// Volume averaged effective dissipation rate, i.e. including the eddy viscosity
/// of the model. Without such a model this is the molecular dissipation rate.
template <typename DYNAMICS, typename T, typename DESCRIPTOR>
T computeEffectiveDissipation(SuperGeometry<T,3>& geometry,
                              SuperLattice<T,DESCRIPTOR>& lattice,
                              T smagoConst, T volume, std::size_t iT,
                              T molecularDissipation)
{
  if constexpr (hasSmagorinskyConstant<DYNAMICS>) {
    ParametersOfOperatorD<T,DESCRIPTOR,DYNAMICS> dynamicsParams{};
    dynamicsParams.template set<descriptors::OMEGA>(lattice.getUnitConverter().getLatticeRelaxationFrequency());
    if constexpr (DYNAMICS::parameters::template contains<descriptors::LATTICE_TIME>()) {
      dynamicsParams.template set<descriptors::LATTICE_TIME>(iT);
    }
    dynamicsParams.template set<collision::LES::SMAGORINSKY>(smagoConst);
    auto effectiveOmega = [&](Cell<T,DESCRIPTOR>& cell) -> double {
      return typename DYNAMICS::CollisionO().computeEffectiveOmega(cell, dynamicsParams);
    };
#if defined (finiteDiff)
    std::list<int> matNumber;
    matNumber.push_back(1);
    SuperLatticePhysEffectiveDissipationFD3D<T, DESCRIPTOR> effectiveDiss(
      geometry, lattice, matNumber, lattice.getUnitConverter(), effectiveOmega);
#else
    SuperLatticePhysEffectiveDissipation3D<T, DESCRIPTOR> effectiveDiss(
      lattice, lattice.getUnitConverter(), smagoConst, effectiveOmega);
#endif
    SuperIntegral3D<T> integralEffectiveDiss(effectiveDiss, geometry, 1);
    int input[3];
    T output[1];
    integralEffectiveDiss(output, input);
    return output[0] / volume;
  }
  else {
    return molecularDissipation;
  }
}

void computeDissipation(MyCase& myCase,
                        util::Timer<MyCase::value_t>& timer,
                        std::size_t iT)
  {
  using T = MyCase::value_t;
  using DESCRIPTOR = MyCase::descriptor_t;

  auto& parameters = myCase.getParameters();
  auto& lattice = myCase.getLattice(NavierStokes{});
  auto& geometry = myCase.getGeometry();
  auto& converter = lattice.getUnitConverter();

  const T maxPhysT = parameters.get<parameters::PHYS_MAX_T>();
  const T smagoConst = parameters.get<parameters::SMAGORINSKY>();
  const std::size_t iTvtk = converter.getLatticeTime(maxPhysT/40.);
  const T volume = parameters.get<parameters::VOLUME>();

  static Gnuplot<T> gplot("Turbulence_Dissipation_Rate");

  if (iT%iTvtk == 0 && iT > 0) {
    std::vector<std::vector<T>> values_DNS;
    if (plotDNS==true) {
      values_DNS = getDNSValues(myCase);
    }
    // write output of velocity as JPEG
    SuperLatticePhysVelocity3D velocity(lattice, converter);
    SuperEuklidNorm3D<T> normVel( velocity );
    BlockReduction3D2D<T> planeReduction( normVel, {0, 0, 1} );
    heatmap::write(planeReduction, iT);

    timer.update(iT);

    int input[3];
    T output[1];

#if defined (finiteDiff)
    std::list<int> matNumber;
    matNumber.push_back(1);
    SuperLatticePhysDissipationFD3D<T, DESCRIPTOR> diss(geometry, lattice, matNumber, lattice.getUnitConverter());
#else
    SuperLatticePhysDissipation3D<T, DESCRIPTOR> diss(lattice, lattice.getUnitConverter());
#endif
    SuperIntegral3D<T> integralDiss(diss, geometry, 1);
    integralDiss(output, input);
    T diss_mol = output[0];
    diss_mol /= volume;
    const T diss_eff = computeEffectiveDissipation<BulkDynamics<T,DESCRIPTOR>>(
      geometry, lattice, smagoConst, volume, iT, diss_mol);

    T diss_eddy = diss_eff - diss_mol;
    if (plotDNS==true) {
      int step = T(iT) / T(iTvtk) + 0.5;
      gplot.setData(lattice.getUnitConverter().getPhysTime(iT), {diss_mol, diss_eddy, diss_eff, values_DNS[step][1]}, {"molecular dissipation rate", "eddy dissipation rate", "effective dissipation rate","Brachet et al."}, "bottom right");
    }
    else {
      gplot.setData(lattice.getUnitConverter().getPhysTime(iT), {diss_mol, diss_eddy, diss_eff}, {"molecular dissipation rate", "eddy dissipation rate", "effective dissipation rate"}, "bottom right");
    }
    gplot.writePNG();
  }
  if (iT == lattice.getUnitConverter().getLatticeTime(maxPhysT)-1) {
    gplot.writePDF();
  }
}

void simulate(MyCase& myCase) {
  using T = MyCase::value_t;
  using DESCRIPTOR = MyCase::descriptor_t;

  auto& lattice = myCase.getLattice(NavierStokes{});
  auto& parameters = myCase.getParameters();

  const T physMaxT = parameters.get<parameters::PHYS_MAX_T>();

  const std::size_t iTmax = myCase.getLattice(NavierStokes{}).getUnitConverter().getLatticeTime(physMaxT);
  util::Timer<T> timer(iTmax, myCase.getGeometry().getStatistics().getNvoxel());
  timer.start();

  auto& geometry = myCase.getGeometry();
  std::list<int> mat;
  mat.push_back(1);
  std::unique_ptr<SuperLatticeF3D<T, DESCRIPTOR>> velocityGradient;
  if constexpr (Model::velocityGradient) {
    velocityGradient.reset(new SuperLatticeVelocityGradientFD3D<T, DESCRIPTOR>(geometry, lattice, mat));
  }

  for (std::size_t iT=0; iT < iTmax; ++iT) {
    lattice.setParameter<descriptors::LATTICE_TIME>(iT);
    if constexpr (Model::velocityGradient) {
      fields::set<descriptors::VELO_GRAD>( lattice, geometry.getMaterialIndicator(1), *velocityGradient );
    }
    /// === Step 8.1: Update the Boundary Values and Fields at Times ===
    setTemporalValues(myCase, iT);

    /// === Step 8.2: Collide and Stream Execution ===
    myCase.getLattice(NavierStokes{}).collideAndStream();

    /// === Step 8.3: Computation and Output of the Results ===
    getResults(myCase, timer, iT);
    computeDissipation(myCase, timer, iT);
  }

  timer.stop();
  timer.printSummary();
}

int main(int argc, char* argv[])
{

  initialize(&argc, &argv);

  MyCase::ParametersD myCaseParameters;
  {
    using namespace olb::parameters;
    myCaseParameters.set<RESOLUTION >(                                                   64);
    myCaseParameters.set<PHYS_MAX_T >(                                                   10);
    myCaseParameters.set<VOLUME     >(util::pow(2.*std::numbers::pi_v<MyCase::value_t>, 3.));
    myCaseParameters.set<REYNOLDS   >(                                                  800);
    myCaseParameters.set<SMAGORINSKY>(                                                  0.1);
  }


  Mesh mesh = createMesh(myCaseParameters);

  /// === Step 4: Create Case ===
  MyCase myCase(myCaseParameters, mesh);

  /// === Step 5: Prepare Geometry ===
  prepareGeometry(myCase);

  /// === Step 6: Prepare Lattice ===
  prepareLattice(myCase);

  /// === Step 7: Definition of Initial, Boundary Values, and Fields ===
  setInitialValues(myCase);

  /// === Step 8: Simulate ===
  simulate(myCase);

  return 0;
}
