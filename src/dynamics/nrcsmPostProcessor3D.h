// SPDX-License-Identifier: GPL-2.0-or-later
#ifndef OLB_NRCSM_POST_PROCESSOR_3D_H
#define OLB_NRCSM_POST_PROCESSOR_3D_H

#include "nrcsmDynamics.h"
#include "velocityGradientPostProcessor3D.h"
#include "geometry/superGeometry.h"
#include <algorithm>
#include <vector>

namespace olb::sgs {
template<typename DYNAMICS> struct NrcsmGeometryExchange { };
template<typename DYNAMICS> struct NrcsmVelocityExchange { };

/// All velocities are produced before communication; all gradients before collision.
template<typename DYNAMICS,typename T,typename DESCRIPTOR>
void prepareNrcsm(SuperLattice<T,DESCRIPTOR>& lattice) try {
  computeGradientVelocities<DYNAMICS,GradientFields>(lattice);
  lattice.getCommunicator(NrcsmVelocityExchange<DYNAMICS>()).communicate();
  computeVelocityGradients<DYNAMICS,GradientFields>(lattice);
  for (int b=0;b<lattice.getLoadBalancer().size();++b) {
    auto& block=gradientBlock(lattice.getBlock(b));
    const auto& parameters=DYNAMICS().getParameters(block);
    const T molecular=parameters.template get<descriptors::OMEGA>();
    const T coefficient=parameters.template get<collision::LES::NRCSM_C>();
    if (!std::isfinite(molecular) || !(molecular>T(0) && molecular<T(2))
        || !std::isfinite(coefficient) || coefficient<T(0))
      throw std::invalid_argument("NRCSM requires finite 0<OMEGA<2 and C1>=0");
    const T* mask=block.template getField<GradientDomain>()[0].data();
    auto& gradient=block.template getField<descriptors::VELO_GRAD>();
    const T* g[9];for (int k=0;k<9;++k) g[k]=gradient[k].data();
    T* nu=block.template getField<NrcsmViscosity>()[0].data();
    T* rate=block.template getField<NrcsmOmega>()[0].data();
    T* ready=block.template getField<NrcsmReady>()[0].data();
    block.forCoreSpatialLocations([&](LatticeR<3> p) {
      const auto id=block.getCellId(p);if (gradientDomainCode(mask[id])!=1) return;
      T local[9];for (int k=0;k<9;++k) local[k]=g[k][id];
      const T viscosity=nrcsmViscosity(local,coefficient);
      const T omega=viscosity==T(0) ? molecular
        : molecular/(T(1)+descriptors::invCs2<T,DESCRIPTOR>()*molecular*viscosity);
      if (!std::isfinite(viscosity) || viscosity<T(0) || !std::isfinite(omega)
          || !(omega>T(0) && omega<T(2)) || omega>molecular)
        throw std::domain_error("NRCSM non-finite/unrepresentable viscosity or effective rate");
      nu[id]=viscosity;rate[id]=omega;ready[id]=T(1);
    });
  }
} catch (const std::exception& error) { nrcsmError(error.what()); }

/** Install once after defineDynamics, before initialize. Static geometry only.
 * Domain 1 must use exactly DYNAMICS. Walls are explicitly tagged stationary
 * halfway no-slip planes; untagged/unavailable samples are never assumed walls.
 * Set forces and parameters before PreCollide, not during its preparation.
 * CPU_SISD, scalar D3Q19/D3Q27, overlap>=2. No automatic SGS opt-in.
 */
template<typename DYNAMICS,typename T,typename DESCRIPTOR>
void installNrcsm(SuperLattice<T,DESCRIPTOR>& lattice,SuperGeometry<T,3>& geometry,
                  std::vector<int> fluidMaterials={1},std::vector<int> wallMaterials={}) try {
  static_assert(DESCRIPTOR::d==3 && (DESCRIPTOR::q==19 || DESCRIPTOR::q==27),
                "NRCSM preparation requires D3Q19 or D3Q27");
  static_assert(std::is_same_v<typename DYNAMICS::descriptor_t,DESCRIPTOR>,"NRCSM descriptor mismatch");
  if (lattice.getOverlap()<2 || fluidMaterials.empty())
    throw std::invalid_argument("NRCSM needs overlap>=2 and nonempty fluid materials");
  auto contains=[](const auto& materials,int value) {
    return std::find(materials.begin(),materials.end(),value)!=materials.end();
  };
  for (int w:wallMaterials) if (contains(fluidMaterials,w))
    throw std::invalid_argument("NRCSM fluid and wall materials overlap");
  int installed=0,count=0;
  for (int b=0;b<lattice.getLoadBalancer().size();++b) {
    auto& block=gradientBlock(lattice.getBlock(b));
    block.forCoreSpatialLocations([&](LatticeR<3> p) {
      if (block.get(p).template getField<GradientDomain>()!=T(0)) installed=1;
      if (contains(fluidMaterials,geometry.getBlockGeometry(b).getMaterial(p))) ++count;
    });
  }
#ifdef PARALLEL_MODE_MPI
  singleton::mpi().reduceAndBcast(installed,MPI_MAX);
  singleton::mpi().reduceAndBcast(count,MPI_SUM);
#endif
  if (installed || count==0) throw std::invalid_argument("NRCSM already installed or no fluid cells");
  for (int b=0;b<lattice.getLoadBalancer().size();++b) {
    auto& block=gradientBlock(lattice.getBlock(b));
    block.forCoreSpatialLocations([&](LatticeR<3> p) {
      const int material=geometry.getBlockGeometry(b).getMaterial(p);
      const bool fluid=contains(fluidMaterials,material);auto cell=block.get(p);
      if (fluid && cell.getDynamics()->id()!=typeid(DYNAMICS))
        throw std::invalid_argument("NRCSM fluid uses different dynamics");
      cell.template setField<GradientDomain>(T(fluid?1:contains(wallMaterials,material)?2:0));
      cell.template setField<GradientVelocity>({T(0),T(0),T(0)});
      cell.template setField<NrcsmReady>(T(0));
    });
  }
  auto& geometryExchange=lattice.getCommunicator(NrcsmGeometryExchange<DYNAMICS>());
  geometryExchange.requestOverlap(2);geometryExchange.template requestField<GradientDomain>();
  geometryExchange.exchangeRequests();geometryExchange.communicate();
  auto& velocityExchange=lattice.getCommunicator(NrcsmVelocityExchange<DYNAMICS>());
  velocityExchange.requestOverlap(2);velocityExchange.template requestField<GradientVelocity>();
  velocityExchange.exchangeRequests();
  validateVelocityTopology<GradientFields>(lattice);
  lattice.template addCustomTask<stage::PreCollide>([&lattice] { prepareNrcsm<DYNAMICS>(lattice); });
} catch (const std::exception& error) { nrcsmError(error.what()); }
} // namespace olb::sgs
#endif
