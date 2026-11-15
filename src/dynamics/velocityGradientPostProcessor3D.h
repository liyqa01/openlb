// SPDX-License-Identifier: GPL-2.0-or-later
// Same-time nine-component velocity gradients in lattice units.
#ifndef OLB_VELOCITY_GRADIENT_POST_PROCESSOR_3D_H
#define OLB_VELOCITY_GRADIENT_POST_PROCESSOR_3D_H

#include "core/superLattice.h"
#include "core/blockLattice.h"
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace olb::sgs {
struct GradientVelocity : descriptors::FIELD_BASE<3> { };
struct GradientDomain : descriptors::FIELD_BASE<1> { };
struct GradientFields { using Velocity=GradientVelocity; using Domain=GradientDomain; };
enum class GradientStencil { Unavailable, Centered, Forward, Backward, LeftWall, RightWall, TwoWalls };
template<typename T> struct GradientDifference { T value; GradientStencil stencil; };
template<typename T> struct GradientSample { T value; int domain; };

// Explicit domain contract: 0 unavailable, 1 fluid, 2 stationary halfway wall.
// A material label alone is never interpreted as a wall location.
template<typename T> int gradientDomainCode(T value) {
  if (value==T(0) || value==T(1) || value==T(2)) return int(value);
  throw std::domain_error("gradient SGS: invalid static domain mask");
}
template <typename T, typename SAMPLER>
GradientDifference<T> differentiateVelocity(SAMPLER sample,T spacing=T(1)) {
  const auto c=sample(0),l=sample(-1),r=sample(1);
  if (l.domain==1 && r.domain==1) {
    return {(r.value-l.value)/(T(2)*spacing),GradientStencil::Centered};
  }
  if (l.domain==2 && r.domain==1) {
    return {(c.value+r.value/T(3))/spacing,GradientStencil::LeftWall};
  }
  if (r.domain==2 && l.domain==1) {
    return {(-c.value-l.value/T(3))/spacing,GradientStencil::RightWall};
  }
  if (l.domain==2 && r.domain==2) {
    return {T(0),GradientStencil::TwoWalls};
  }
  if (r.domain==1) {
    const auto rr=sample(2);
    if (rr.domain==1) {
      return {(T(4)*(r.value-c.value)-(rr.value-c.value))/(T(2)*spacing),GradientStencil::Forward};
    }
  }
  if (l.domain==1) {
    const auto ll=sample(-2);
    if (ll.domain==1) {
      return {(T(4)*(c.value-l.value)-(c.value-ll.value))/(T(2)*spacing),GradientStencil::Backward};
    }
  }
  return {T(0),GradientStencil::Unavailable};
}

template <typename T,typename DESCRIPTOR>
auto& gradientBlock(BlockLattice<T,DESCRIPTOR>& block) {
  if (block.getPlatform()!=Platform::CPU_SISD) {
    throw std::invalid_argument("gradient SGS preparation requires CPU_SISD storage");
  }
  return static_cast<ConcreteBlockLattice<T,DESCRIPTOR,Platform::CPU_SISD>&>(block);
}

template <typename FIELDS,typename T,typename DESCRIPTOR>
void validateVelocityTopology(SuperLattice<T,DESCRIPTOR>& lattice) {
  for (int iC=0;iC<lattice.getLoadBalancer().size();++iC) {
    auto& block=gradientBlock(lattice.getBlock(iC));
    const T* domain=block.template getField<typename FIELDS::Domain>()[0].data();
    const std::ptrdiff_t stride[3]={block.getNeighborDistance({1,0,0}),
      block.getNeighborDistance({0,1,0}),block.getNeighborDistance({0,0,1})};
    block.forCoreSpatialLocations([&](LatticeR<3> loc) {
      const auto id=block.getCellId(loc);
      if (gradientDomainCode(domain[id])!=1) return;
      for (int d=0;d<3;++d) {
        const T* mask=domain+id;
        const auto derivative=differentiateVelocity<T>([&](int offset) {
          return GradientSample<T>{T(0),gradientDomainCode(mask[offset*stride[d]])};
        });
        if (derivative.stencil==GradientStencil::Unavailable) {
          throw std::invalid_argument("gradient SGS: no second-order velocity stencil at cuboid "
            +std::to_string(lattice.getLoadBalancer().glob(iC))+", cell "
            +std::to_string(loc[0])+","+std::to_string(loc[1])+","+std::to_string(loc[2])
            +", axis "+std::to_string(d)
            +"; supply connected fluid nodes or explicit stationary halfway walls");
        }
      }
    });
  }
}

/// Read f^n and the current force through the actual selected force-centred
/// momenta. No velocity reconstructed from another model or previous step is used.
template <typename DYNAMICS,typename FIELDS,typename T,typename DESCRIPTOR>
void computeGradientVelocities(SuperLattice<T,DESCRIPTOR>& lattice) {
  for (int iC=0;iC<lattice.getLoadBalancer().size();++iC) {
    auto& block=gradientBlock(lattice.getBlock(iC));
    const T* domain=block.template getField<typename FIELDS::Domain>()[0].data();
    auto& velocity=block.template getField<typename FIELDS::Velocity>();
    T* values[3]={velocity[0].data(),velocity[1].data(),velocity[2].data()};
    cpu::Cell<T,DESCRIPTOR,Platform::CPU_SISD> cell(block);
    block.forCoreSpatialLocations([&](LatticeR<3> loc) {
      const auto id=block.getCellId(loc);
      if (gradientDomainCode(domain[id])!=1) return;
      cell.setCellId(id);
      T rho,u[3];typename DYNAMICS::MomentaF().computeRhoU(cell,rho,u);
      if (!std::isfinite(rho) || !(rho>T(0))
          || !std::isfinite(u[0]) || !std::isfinite(u[1]) || !std::isfinite(u[2])) {
        throw std::domain_error("gradient SGS: invalid density or force-centred velocity before halo exchange");
      }
      for (int j=0;j<3;++j) values[j][id]=u[j];
    });
  }
}

/// All nine row-major dui/dxj entries use the just-exchanged velocity field.
template <typename DYNAMICS,typename FIELDS,typename T,typename DESCRIPTOR>
void computeVelocityGradients(SuperLattice<T,DESCRIPTOR>& lattice) {
  for (int iC=0;iC<lattice.getLoadBalancer().size();++iC) {
    auto& block=gradientBlock(lattice.getBlock(iC));
    const T* domain=block.template getField<typename FIELDS::Domain>()[0].data();
    auto& velocity=block.template getField<typename FIELDS::Velocity>();
    const T* values[3]={velocity[0].data(),velocity[1].data(),velocity[2].data()};
    auto& gradient=block.template getField<descriptors::VELO_GRAD>();
    T* grads[9];for (int k=0;k<9;++k) grads[k]=gradient[k].data();
    const std::ptrdiff_t stride[3]={block.getNeighborDistance({1,0,0}),
      block.getNeighborDistance({0,1,0}),block.getNeighborDistance({0,0,1})};
    block.forCoreSpatialLocations([&](LatticeR<3> loc) {
      const auto id=block.getCellId(loc);
      if (gradientDomainCode(domain[id])!=1) return;
      T g[9];
      for (int d=0;d<3;++d) {
        const T* mask=domain+id;
        const bool centered=mask[-stride[d]]==T(1) && mask[stride[d]]==T(1);
        for (int j=0;j<3;++j) {
          const T* u=values[j]+id;
          if (centered) {
            g[j*3+d]=(u[stride[d]]-u[-stride[d]])/T(2);
          } else {
            const auto derivative=differentiateVelocity<T>([&](int offset) {
              const auto delta=offset*stride[d];
              return GradientSample<T>{u[delta],gradientDomainCode(mask[delta])};
            });
            if (derivative.stencil==GradientStencil::Unavailable) {
              throw std::domain_error("gradient SGS: velocity stencil became unavailable after setup");
            }
            g[j*3+d]=derivative.value;
          }
          if (!std::isfinite(g[j*3+d])) {
            throw std::domain_error("gradient SGS: non-finite velocity gradient");
          }
          grads[j*3+d][id]=g[j*3+d];
        }
      }
    });
  }
}


} // namespace olb::sgs
#endif
