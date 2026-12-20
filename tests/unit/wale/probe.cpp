// SPDX-License-Identifier: GPL-2.0-or-later
#include "olb3D.h"
#include <iomanip>
#include <iostream>
#include <limits>

#ifdef WALE_FLOAT
using T=float;
#else
using T=double;
#endif
#if WALE_Q == 27
using D=olb::descriptors::D3Q27<olb::descriptors::VELO_GRAD>;
#else
using D=olb::descriptors::D3Q19<olb::descriptors::VELO_GRAD>;
#endif
using Dynamics=olb::WALEBGKdynamics<T,D>;

int main() {
  std::cout<<std::setprecision(std::numeric_limits<T>::max_digits10);
  T omega,cw;
  while (std::cin>>omega>>cw) {
    olb::FieldD<T,D,olb::descriptors::VELO_GRAD> g;
    for (int j=0;j<9;++j) if (!(std::cin>>g[j])) return 2;
    olb::CellD<T,D> cell;
    cell.setField<olb::descriptors::VELO_GRAD>(g);
    olb::ParametersOfOperatorD<T,D,Dynamics> params;
    params.set<olb::descriptors::OMEGA>(omega);
    params.set<olb::collision::LES::SMAGORINSKY>(cw);
    auto c=Dynamics::CollisionO();
#ifdef WALE_BEFORE
    const T effective=c.computeEffectiveOmega(cell,params);
    std::cout<<(T{1}/effective-T{1}/omega)/T{3}<<' '<<effective<<'\n';
#else
    std::cout<<c.computeTurbulentViscosity(g,cw)<<' '
             <<c.computeEffectiveOmega(cell,params)<<'\n';
#endif
  }
  return std::cin.eof()?0:3;
}
