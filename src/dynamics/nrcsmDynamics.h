// SPDX-License-Identifier: GPL-2.0-or-later
#ifndef OLB_NRCSM_DYNAMICS_H
#define OLB_NRCSM_DYNAMICS_H

#include "dynamics.h"
#include "sgsNrcsm.h"
#include "core/singleton.h"
#include <iostream>
#include <stdexcept>

namespace olb::sgs {
struct NrcsmViscosity : descriptors::FIELD_BASE<1> { };
struct NrcsmOmega : descriptors::FIELD_BASE<1> { };
struct NrcsmReady : descriptors::FIELD_BASE<1> {
  template<typename T,typename DESCRIPTOR>
  static constexpr auto getInitialValue() { return FieldD<T,DESCRIPTOR,NrcsmReady>(T(-1)); }
};

[[noreturn]] inline void nrcsmError(const std::string& message) {
#ifdef PARALLEL_MODE_MPI
  if (singleton::mpi().getSize()>1) {
    std::cerr<<"[NRCSM rank="<<singleton::mpi().getRank()<<"] FATAL: "<<message<<std::endl;
    singleton::exit(2);
  }
#endif
  throw std::domain_error(message);
}
}

namespace olb::collision {
namespace LES {
struct NRCSM_C : descriptors::FIELD_BASE<1> {
  template<typename T,typename DESCRIPTOR>
  static constexpr auto getInitialValue() { return FieldD<T,DESCRIPTOR,NRCSM_C>(T(.05)); }
  template<typename T,typename DESCRIPTOR,typename FIELD>
  static bool isValid(FieldD<T,DESCRIPTOR,FIELD> value) {
    return std::isfinite(value[0]) && value[0]>=T(0);
  }
};
}

/// BGK rate prepared from same-time spatial velocity derivatives; no stress estimator.
struct NrcsmBGK {
  using parameters=meta::list<descriptors::OMEGA,LES::NRCSM_C>;
  static std::string getName() { return "NrcsmBGK"; }
  template<typename DESCRIPTOR,typename MOMENTA,typename EQUILIBRIUM>
  struct type {
    static constexpr bool is_vectorizable=false;
    using Inner=typename BGK::template type<DESCRIPTOR,MOMENTA,EQUILIBRIUM>;
    template<concepts::Cell CELL,concepts::Parameters PARAMETERS,typename V=typename CELL::value_t>
    CellStatistic<V> apply(CELL& cell,PARAMETERS& parameters) {
      static_assert(DESCRIPTOR::d==3 && (DESCRIPTOR::q==19 || DESCRIPTOR::q==27),
                    "NRCSM BGK requires D3Q19 or D3Q27");
      if constexpr (!std::is_floating_point_v<V>) {
        throw std::domain_error("NRCSM preparation requires CPU scalar arithmetic; symbolic optimization unavailable");
      } else {
      const V molecular=parameters.template get<descriptors::OMEGA>();
      const V coefficient=parameters.template get<LES::NRCSM_C>();
      const V nu=cell.template getField<sgs::NrcsmViscosity>();
      const V omega=cell.template getField<sgs::NrcsmOmega>();
      if (cell.template getField<sgs::NrcsmReady>()==V(-1)
          && molecular==V(0) && nu==V(0) && omega==V(0)) {
        // OpenLB numeric field discovery uses a synthetic zero-parameter
        // cell. The supported real lifecycle calls installNrcsm, which
        // replaces this sentinel before any collision. A valid molecular
        // rate without preparation is still rejected below. Read all fields.
        parameters.template set<descriptors::OMEGA>(V(1));
        return Inner().apply(cell,parameters);
      }
      if (cell.template getField<sgs::NrcsmReady>()!=V(1))
        sgs::nrcsmError("NRCSM preparation missing: installNrcsm before initialize/collideAndStream");
      if (!std::isfinite(molecular) || !(molecular>V(0) && molecular<V(2))
          || !std::isfinite(coefficient) || coefficient<V(0)
          || !std::isfinite(nu) || nu<V(0) || !std::isfinite(omega)
          || !(omega>V(0) && omega<V(2)) || omega>molecular)
        sgs::nrcsmError("NRCSM invalid molecular parameter, viscosity or effective rate");
      cell.template setField<sgs::NrcsmReady>(V(0));
      // Tuple copies parameters per cell. Guo's outer rule sees this same local
      // effective omega; the shared molecular OMEGA is never overwritten.
      parameters.template set<descriptors::OMEGA>(omega);
      return Inner().apply(cell,parameters);
      }
    }
  };
};
}

namespace olb {
template<typename T,typename DESCRIPTOR,typename MOMENTA=momenta::BulkTuple>
using NRCSMBGKdynamics=dynamics::Tuple<T,DESCRIPTOR,MOMENTA,
  equilibria::SecondOrder,collision::NrcsmBGK>;
template<typename T,typename DESCRIPTOR,typename MOMENTA=momenta::BulkTuple>
using ForcedNRCSMBGKdynamics=dynamics::Tuple<T,DESCRIPTOR,MOMENTA,
  equilibria::SecondOrder,collision::NrcsmBGK,forcing::Guo<momenta::Forced>>;
}
#endif
