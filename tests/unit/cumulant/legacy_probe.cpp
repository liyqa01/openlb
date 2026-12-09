// SPDX-License-Identifier: GPL-2.0-or-later
// Compiles unchanged against the public release and the proposed extension.
#include "olb3D.h"
#include "olb3D.hh"
#include <iomanip>

int main() {
  using T = double;
  using D = olb::descriptors::D3Q27<olb::descriptors::tag::CUM>;
#ifdef REFERENCE_COLLISION_ONLY
  // The unmodified published Tuple fails its D2Q9 concept probe. Exercise its
  // actual D3Q27 collision/equilibrium without changing the numerical source.
  using Collision = olb::collision::CUM::type<D,olb::momenta::BulkTuple,olb::equilibria::SecondOrder>;
  using Parameters = olb::StaticParametersD<T,D>::include<olb::collision::CUM::parameters>;
  using Equilibrium = olb::equilibria::SecondOrder::type<D,olb::momenta::BulkTuple>;
  using Momenta = olb::momenta::BulkTuple::type<D>;
#else
  using Dynamics = olb::LegacyCUMdynamics<T,D>;
  using Parameters = olb::StaticParametersD<T,D>::include<Dynamics::parameters>;
  using Equilibrium = Dynamics::EquilibriumF;
  using Momenta = Dynamics::MomentaF;
#endif
  std::cout << std::setprecision(17) << olb::collision::CUM::getName() << '\n';
  for (int sample=0; sample<32; ++sample) {
    T rho = 1.01, u[3] = {.037,-.019,.011}, equilibrium[27];
    olb::CellD<T,D> cell;
    Equilibrium().compute(cell,rho,u,equilibrium);
    for (int q=0; q<27; ++q) {
      cell[q] = equilibrium[q] + .0003*std::sin((q+1)*(sample+1.));
      std::cout << equilibrium[q] << '\n';
    }
    Parameters parameters;
    parameters.set<olb::descriptors::OMEGA>(1.1+.02*sample);
#ifdef REFERENCE_COLLISION_ONLY
    Collision().apply(cell,parameters);
#else
    Dynamics().collide(cell,parameters);
#endif
    for (int q=0; q<27; ++q) std::cout << cell[q] << '\n';
    T moments[27];
    olb::cum<D>::computeMomenta(moments,cell,u);
    for (T x : moments) std::cout << x << '\n';
    olb::cum<D>::computePopulations(moments,cell,u);
    for (int q=0; q<27; ++q) std::cout << cell[q] << '\n';
    Momenta().computeRhoU(cell,rho,u);
    #ifdef REFERENCE_COLLISION_ONLY
    olb::cum<D>::cumCollision(cell,1.8,rho,u);
#else
    olb::cum<D>::legacyCollision(cell,1.8,rho,u);
#endif
    for (int q=0; q<27; ++q) std::cout << cell[q] << '\n';
#ifndef REFERENCE_COLLISION_ONLY
    olb::CellD<T,D> extended,control;
    for (int q=0;q<27;++q) extended[q]=control[q]=cell[q];
    const T limits[3]={0,0,0};
    olb::cum<D>::cumCollision(extended,1.8,rho,u,1.0);
    olb::cum<D>::collide<olb::cumulant::K15>(control,1.8,1.0,rho,u,limits);
    for(int q=0;q<27;++q) if(extended[q]!=control[q])return 4;
#endif
  }
}
