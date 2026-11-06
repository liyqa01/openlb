// SPDX-License-Identifier: GPL-2.0-or-later
// Same-time finite differences for the standard KF3/KF3L cumulant kernel.
#ifndef OLB_CUMULANT_POST_PROCESSOR_3D_H
#define OLB_CUMULANT_POST_PROCESSOR_3D_H

#include "core/superLattice.h"
#include "geometry/superGeometry.h"
#include "collisionCUM.h"
#include <algorithm>
#include <cstddef>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace olb::cumulant {

enum class Stencil { Unavailable, Centered, Forward, Backward, LeftWall, RightWall, TwoWalls };

template <typename T> struct Difference {
  T value;
  Stencil stencil;
};
template <typename T> struct Sample {
  T value;
  int domain; // FD_DOMAIN: 0 unavailable, 1 fluid, 2 stationary halfway wall
};

/** Second-order derivative of a scalar along one coordinate axis.
 * Prefer three fluid values. For under-resolved narrow passages only,
 * a quadratic through q=0 at an explicitly known stationary halfway wall
 * replaces the missing fluid sample. No wall position is inferred from a mask.
 * All coordinates and output are lattice units unless spacing is supplied.
 */
template <typename T, typename SAMPLER>
Difference<T> differentiate(SAMPLER sample, T spacing=T(1)) {
  const auto c=sample(0), l=sample(-1), r=sample(1);
  if (l.domain==1 && r.domain==1) {
    return {(r.value-l.value)/(T(2)*spacing),Stencil::Centered};
  }
  if (r.domain==1) {
    const auto rr=sample(2);
    if (rr.domain==1) {
      return {(T(4)*(r.value-c.value)-(rr.value-c.value))/(T(2)*spacing),Stencil::Forward};
    }
  }
  if (l.domain==1) {
    const auto ll=sample(-2);
    if (ll.domain==1) {
      return {(T(4)*(c.value-l.value)-(c.value-ll.value))/(T(2)*spacing),Stencil::Backward};
    }
  }
  // Lagrange polynomial on {-1/2,0,1}, or its reflection. The wall value
  // is exactly zero because q_d=u_d D_d u_d and the wall is stationary no-slip.
  if (l.domain==2 && r.domain==1) {
    return {(c.value+r.value/T(3))/spacing,Stencil::LeftWall};
  }
  if (r.domain==2 && l.domain==1) {
    return {(-c.value-l.value/T(3))/spacing,Stencil::RightWall};
  }
  if (l.domain==2 && r.domain==2) {
    return {T(0),Stencil::TwoWalls}; // quadratic on {-1/2,0,+1/2}
  }
  return {T(0),Stencil::Unavailable};
}

/// Dynamic q and static geometry have different exchange frequencies.
template <typename DYNAMICS> struct AdvectionExchange { };
template <typename DYNAMICS> struct AdvectionGeometryExchange { };

/// Reuse OpenLB's fatal MPI path only on failure; serial callers keep exceptions.
inline void handleAdvectionError(const std::exception& error) {
#ifdef PARALLEL_MODE_MPI
  if (singleton::mpi().getSize()>1) {
    std::cerr<<"[KF3 rank="<<singleton::mpi().getRank()
             <<"] FATAL: "<<error.what()<<std::endl;
    singleton::exit(2);
  }
#else
  (void)error;
#endif
}

/// Setup validates the stencil using the mask alone, never unprepared q/H.
template <typename T, typename DESCRIPTOR>
void validateAdvectionTopology(SuperLattice<T,DESCRIPTOR>& lattice) {
  for (int iC=0; iC<lattice.getLoadBalancer().size(); ++iC) {
    auto& block=lattice.getBlock(iC);
    block.forCoreSpatialLocations([&](LatticeR<3> loc) {
      if (block.get(loc).template getField<FD_DOMAIN>()!=T(1)) return;
      for (int d=0; d<3; ++d) {
        auto derivative=differentiate<T>([&](int offset) {
          auto p=loc;p[d]+=offset;
          return Sample<T>{T(0),int(block.get(p).template getField<FD_DOMAIN>())};
        });
        if (derivative.stencil==Stencil::Unavailable) {
          throw std::runtime_error("KF3: no second-order stencil at setup, cuboid "
            +std::to_string(lattice.getLoadBalancer().glob(iC))+", cell "
            +std::to_string(loc[0])+","+std::to_string(loc[1])+","+std::to_string(loc[2])
            +", axis "+std::to_string(d)
            +"; supply three connected fluid nodes or explicit stationary halfway walls");
        }
      }
    });
  }
}

template <typename T, typename DESCRIPTOR>
auto& advectionBlock(BlockLattice<T,DESCRIPTOR>& block) {
  if (block.getPlatform()!=Platform::CPU_SISD) {
    throw std::invalid_argument("KF3 finite differences require CPU_SISD storage");
  }
  return static_cast<ConcreteBlockLattice<T,DESCRIPTOR,Platform::CPU_SISD>&>(block);
}

template <typename T, typename DESCRIPTOR>
void computeAdvectionDifferences(SuperLattice<T,DESCRIPTOR>& lattice) {
  for (int iC=0; iC<lattice.getLoadBalancer().size(); ++iC) {
    auto& block=advectionBlock(lattice.getBlock(iC));
    // Resolve host columns once per block. Constructing a generic neighbor Cell
    // would also fetch all 27 population pointers, although H only needs q.
    auto& flux=block.template getField<ADVECTION_FLUX>();
    auto& correction=block.template getField<ADVECTION_CORRECTION>();
    const T* domain=block.template getField<FD_DOMAIN>()[0].data();
    const T* q[3]={flux[0].data(),flux[1].data(),flux[2].data()};
    T* h[3]={correction[0].data(),correction[1].data(),correction[2].data()};
    const std::ptrdiff_t stride[3]={block.getNeighborDistance({1,0,0}),
      block.getNeighborDistance({0,1,0}),block.getNeighborDistance({0,0,1})};
    block.forCoreSpatialLocations([&](LatticeR<3> loc) {
      const auto id=block.getCellId(loc);
      if (domain[id]!=T(1)) return;
      for (int d=0; d<3; ++d) {
        const T* values=q[d]+id;
        const T* mask=domain+id;
        // The common interior stencil needs no topology-dependent Cell access.
        if (mask[-stride[d]]==T(1) && mask[stride[d]]==T(1)) {
          h[d][id]=(values[stride[d]]-values[-stride[d]])/T(2);
          continue;
        }
        auto derivative=differentiate<T>([&](int offset) {
          const auto delta=offset*stride[d];
          return Sample<T>{values[delta],int(mask[delta])};
        });
        if (derivative.stencil==Stencil::Unavailable) {
          throw std::runtime_error("KF3: no second-order stencil at cuboid "
            +std::to_string(lattice.getLoadBalancer().glob(iC))+", cell "
            +std::to_string(loc[0])+","+std::to_string(loc[1])+","+std::to_string(loc[2])
            +", axis "+std::to_string(d)
            +"; supply three connected fluid nodes or explicit stationary halfway walls");
        }
        h[d][id]=derivative.value;
      }
    });
  }
}

/** Recompute every q from f^n before any collision modifies f^n.
 * The communication is a global stage boundary, including MPI rank halos.
 * Dynamics parameters and force-centered momenta come from the actual selected
 * DYNAMICS; no separate post-processor parameter copy can become stale.
 */
template <typename DYNAMICS, typename T, typename DESCRIPTOR>
void computeAdvectionFluxes(SuperLattice<T,DESCRIPTOR>& lattice) {
  static_assert(DYNAMICS::CollisionO::advectionCorrection,
                "Only KF3 and KF3L require the nonlocal pre-collision stage");
  static_assert(std::is_same_v<typename DYNAMICS::descriptor_t,DESCRIPTOR>,
                "KF3 Dynamics and SuperLattice descriptors must match");
  lattice.validateParameters();
  for (int iC=0; iC<lattice.getLoadBalancer().size(); ++iC) {
    auto& block=advectionBlock(lattice.getBlock(iC));
    auto& parameters=DYNAMICS().getParameters(block);
    const T omega=parameters.template get<descriptors::OMEGA>();
    T omega2=T(1);
    if constexpr (DYNAMICS::parameters::template contains<collision::CUM_BULK_OMEGA>()) {
      omega2=parameters.template get<collision::CUM_BULK_OMEGA>();
    }
    const T* domain=block.template getField<FD_DOMAIN>()[0].data();
    auto& field=block.template getField<ADVECTION_FLUX>();
    T* q[3]={field[0].data(),field[1].data(),field[2].data()};
    cpu::Cell<T,DESCRIPTOR,Platform::CPU_SISD> cell(block);
    block.forCoreSpatialLocations([&](LatticeR<3> loc) {
      const auto id=block.getCellId(loc);
      if (domain[id]!=T(1)) return;
      cell.setCellId(id);
      T rho,u[3],flux[3];
      typename DYNAMICS::MomentaF().computeRhoU(cell,rho,u);
      cum<DESCRIPTOR>::computeAdvectionFlux(cell,rho,u,omega,omega2,flux);
      if (!std::isfinite(rho) || !(rho>T(0))
          || !std::isfinite(flux[0]) || !std::isfinite(flux[1]) || !std::isfinite(flux[2])) {
        throw std::domain_error("KF3: non-finite q or invalid density before halo exchange");
      }
      for (int d=0; d<3; ++d) q[d][id]=flux[d];
    });
  }
}

template <typename DYNAMICS, typename T, typename DESCRIPTOR>
void prepareAdvectionCorrection(SuperLattice<T,DESCRIPTOR>& lattice) try {
  computeAdvectionFluxes<DYNAMICS>(lattice);
  lattice.getCommunicator(AdvectionExchange<DYNAMICS>()).communicate();
  computeAdvectionDifferences(lattice);
} catch (const std::exception& error) {
  handleAdvectionError(error);
  throw;
}

/** Install once, after defineDynamics and geometry preparation, before stepping.
 * Requires static fluid geometry and CPU_SISD (serial/OpenMP/MPI host storage).
 * All marked fluid cells must use DYNAMICS. Wall materials are optional and
 * MUST denote stationary halfway no-slip walls, not generic solid materials.
 * Geometry remains owned by the caller; the scheduled task captures only the
 * lattice, whose lifetime includes the task. Parameters may be set afterwards.
 */
template <typename DYNAMICS, typename T, typename DESCRIPTOR>
void installAdvectionCorrection(SuperLattice<T,DESCRIPTOR>& lattice,
                                SuperGeometry<T,3>& geometry,
                                std::vector<int> fluidMaterials={1},
                                std::vector<int> halfwayWallMaterials={}) try {
  static_assert(DYNAMICS::CollisionO::advectionCorrection,"Select KF3 or KF3L");
  static_assert(std::is_same_v<typename DYNAMICS::descriptor_t,DESCRIPTOR>,
                "KF3 Dynamics and SuperLattice descriptors must match");
  static_assert(DESCRIPTOR::template provides<ADVECTION_FLUX>()
             && DESCRIPTOR::template provides<ADVECTION_CORRECTION>()
             && DESCRIPTOR::template provides<FD_DOMAIN>(),"KF3 descriptor fields missing");
  if (lattice.getOverlap()<2) throw std::invalid_argument("KF3 requires overlap >= 2");
  if (fluidMaterials.empty()) throw std::invalid_argument("KF3 fluid material list is empty");
  // This mask belongs to one installed KF3 stage. Registering another task
  // would duplicate work and could mix different Dynamics at the same time.
  int installed = 0;
  for (int iC=0; iC<lattice.getLoadBalancer().size(); ++iC) {
    auto& block=advectionBlock(lattice.getBlock(iC));
    const T* mask=block.template getField<FD_DOMAIN>()[0].data();
    block.forCoreSpatialLocations([&](LatticeR<3> loc) {
      if (mask[block.getCellId(loc)]!=T(0)) installed=1;
    });
  }
#ifdef PARALLEL_MODE_MPI
  singleton::mpi().reduceAndBcast(installed,MPI_MAX);
#endif
  if (installed) throw std::invalid_argument(
    "KF3 correction already installed or FD_DOMAIN initialized; use one stage per lattice");
  auto contains=[](const auto& materials,int material) {
    return std::find(materials.begin(),materials.end(),material)!=materials.end();
  };
  for (int m:halfwayWallMaterials) {
    if (contains(fluidMaterials,m)) throw std::invalid_argument("KF3 wall/fluid materials overlap");
  }
  for (int iC=0; iC<lattice.getLoadBalancer().size(); ++iC) {
    auto& block=lattice.getBlock(iC);
    if (block.getPlatform()!=Platform::CPU_SISD) {
      throw std::invalid_argument("KF3 finite-difference setup currently supports CPU_SISD only");
    }
    block.forCoreSpatialLocations([&](LatticeR<3> loc) {
      const int material=geometry.getBlockGeometry(iC).getMaterial(loc);
      auto cell=block.get(loc);
      if (contains(fluidMaterials,material)
          && cell.getDynamics()->id()!=typeid(DYNAMICS)) {
        throw std::invalid_argument("KF3 fluid material does not use the supplied Dynamics");
      }
      cell.template setField<FD_DOMAIN>(T(contains(fluidMaterials,material) ? 1
                                : contains(halfwayWallMaterials,material) ? 2 : 0));
    });
  }
  // Geometry is immutable for this installed stage; communicate its mask once.
  auto& geometryExchange=lattice.getCommunicator(AdvectionGeometryExchange<DYNAMICS>());
  geometryExchange.requestOverlap(2);
  geometryExchange.template requestField<FD_DOMAIN>();
  geometryExchange.exchangeRequests();
  geometryExchange.communicate();
  auto& communicator=lattice.getCommunicator(AdvectionExchange<DYNAMICS>());
  communicator.requestOverlap(2);
  communicator.template requestField<ADVECTION_FLUX>();
  communicator.exchangeRequests();
  validateAdvectionTopology(lattice);
  lattice.template addCustomTask<stage::PreCollide>([&lattice]() {
    prepareAdvectionCorrection<DYNAMICS>(lattice);
  });
} catch (const std::exception& error) {
  handleAdvectionError(error);
  throw;
}

} // namespace olb::cumulant
#endif
