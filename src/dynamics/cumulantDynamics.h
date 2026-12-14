/*  This file is part of the OpenLB library
 *
 *  Copyright (C) 2022 Pavel Eichler, Louis Kronberg, Stephan Simonis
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

#ifndef CUM_DYNAMICS_H
#define CUM_DYNAMICS_H

#include "dynamics/dynamics.h"
#include "collisionCUM.h"

namespace olb {

namespace equilibria {

/// D3Q27 fixed point with variance 1/3 and vanishing mixed cumulants.
/// Tensor Lagrange inversion gives p0=2/3-u^2, p(+/-)=(1/3+u^2+/-u)/2.
/// Accumulate rho*product(p)-product(weights) without subtracting backgrounds.
struct CumulantProduct {
  using parameters = meta::list<>;
  static std::string getName() { return "CumulantProduct"; }

  template <typename DESCRIPTOR, typename MOMENTA>
  struct type {
    // OpenLB probes equilibrium concepts with a D2Q9 placeholder. The actual
    // collision kernel enforces D3Q27, so type formation must remain generic.
    using MomentaF = typename MOMENTA::template type<DESCRIPTOR>;

    template <typename CELL, typename RHO, typename U, typename FEQ, typename V=typename CELL::value_t>
    CellStatistic<V> compute(CELL&, RHO& rho, U& u, FEQ& fEq) any_platform {
      for (int q=0; q<DESCRIPTOR::q; ++q) {
        V shifted=rho-V(1), background=V(1);
        for (int d=0; d<DESCRIPTOR::d; ++d) {
          const int c=descriptors::c<DESCRIPTOR>(q,d);
          const V weight=c ? V(1)/V(6) : V(2)/V(3);
          const V delta=c ? (u[d]*u[d]+V(c)*u[d])/V(2) : -u[d]*u[d];
          shifted=shifted*(weight+delta)+background*delta;
          background*=weight;
        }
        fEq[q]=shifted;
      }
      return {rho,util::normSqr<V,DESCRIPTOR::d>(u)};
    }

    template <typename CELL, typename PARAMETERS, typename FEQ, typename V=typename CELL::value_t>
    CellStatistic<V> compute(CELL& cell, PARAMETERS&, FEQ& fEq) any_platform {
      V rho,u[DESCRIPTOR::d];
      MomentaF().computeRhoU(cell,rho,u);
      return compute(cell,rho,u,fEq);
    }
  };
};

} // namespace equilibria

namespace cumulant {
// Historical replay retains its original equilibrium as well as its collision.
template <typename MODEL> struct DynamicsSelection {
  using Equilibrium = equilibria::CumulantProduct;
  using Collision = collision::CUM::WithModel<MODEL>;
};
template <> struct DynamicsSelection<Legacy> {
  using Equilibrium = equilibria::SecondOrder;
  using Collision = collision::LegacyCUM;
};
} // namespace cumulant

/**
 * D3Q27 cumulant collision shared by K15, K17, K17L, KF3 and KF3L.
 * Based on Geier et al. (2015, 2017, 2021) and module_collision.f90.
 * The fourth template argument selects the verified model (default K15).
 * LegacyCUMdynamics explicitly replays the pre-extension numerical behavior.
 */
template<typename T, typename DESCRIPTOR, typename MOMENTA=momenta::BulkTuple,
         typename MODEL=cumulant::K15>
using CUMdynamics = dynamics::Tuple<
  T, DESCRIPTOR,
  MOMENTA,
  typename cumulant::DynamicsSelection<MODEL>::Equilibrium,
  typename cumulant::DynamicsSelection<MODEL>::Collision
>;

/** Historical replay only. The published structured binding copies moments,
 * so its relaxation does not reach the inverse transform. Prefer a verified model.
 */
template<typename T, typename DESCRIPTOR, typename MOMENTA=momenta::BulkTuple>
using LegacyCUMdynamics = CUMdynamics<T,DESCRIPTOR,MOMENTA,cumulant::Legacy>;

/// Cumulant collision with an independently adjustable bulk relaxation rate.
template<typename T, typename DESCRIPTOR, typename MOMENTA=momenta::BulkTuple,
         typename MODEL=cumulant::K15>
using CUMWithBulkDynamics = dynamics::Tuple<
  T, DESCRIPTOR,
  MOMENTA,
  equilibria::CumulantProduct,
  collision::CUM::WithModel<MODEL,true>
>;

/** Cumulant forcing through a force-centered reference velocity.
 *
 * The kernel reverses the first central moments, applying the full momentum
 * increment when the reference velocity contains FORCE/2. Do not add Guo
 * forcing on top: that would apply the force twice.
 */
template<typename T, typename DESCRIPTOR, typename MOMENTA=momenta::BulkTuple,
         typename MODEL=cumulant::K15>
using ForcedCUMdynamics = dynamics::Tuple<
  T, DESCRIPTOR,
  momenta::ForcedWithStress<MOMENTA>,
  equilibria::CumulantProduct,
  collision::CUM::WithModel<MODEL>
>;

template<typename T, typename DESCRIPTOR, typename MOMENTA=momenta::BulkTuple,
         typename MODEL=cumulant::K15>
using ForcedCUMWithBulkDynamics = dynamics::Tuple<
  T, DESCRIPTOR,
  momenta::ForcedWithStress<MOMENTA>,
  equilibria::CumulantProduct,
  collision::CUM::WithModel<MODEL,true>
>;

}
#include "cumulantPostProcessor3D.h"
#endif
