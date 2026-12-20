// SPDX-License-Identifier: GPL-2.0-or-later
// Output all populations to compare unchanged BGK/Smagorinsky/Guo paths.
#include "olb3D.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
using namespace olb;
template<typename T,typename D,typename DY>
void run(const char* label) {
  for (int n=0;n<24;++n) {
    CellD<T,D> cell;
    for (int i=0;i<D::q;++i) cell[i]=T(.0001*std::sin(.31*(n+1)*(i+1)));
    cell.template setField<descriptors::FORCE>({T(1e-6),T(-2e-6),T(3e-6)});
    ParametersOfOperatorD<T,D,DY> params;
    params.template set<descriptors::OMEGA>(T(1.3+.01*n));
    if constexpr (DY::parameters::template contains<collision::LES::SMAGORINSKY>())
      params.template set<collision::LES::SMAGORINSKY>(T(.15));
    for (int step=0;step<3;++step) {
      auto stats=typename DY::CollisionO().apply(cell,params);
      std::cout<<label<<' '<<sizeof(T)<<' '<<D::q<<' '<<n<<' '<<step;
      for (int i=0;i<D::q;++i) std::cout<<' '<<cell[i];
      std::cout<<' '<<stats.rho<<' '<<stats.uSqr<<' '
               <<params.template get<descriptors::OMEGA>()<<'\n';
    }
  }
}
template<typename T,typename D>void all() {
  run<T,D,BGKdynamics<T,D>>("BGK");
  run<T,D,ForcedBGKdynamics<T,D>>("GuoBGK");
  run<T,D,SmagorinskyBGKdynamics<T,D>>("Smagorinsky");
  run<T,D,SmagorinskyForcedBGKdynamics<T,D>>("GuoSmagorinsky");
}
int main() {
  std::cout<<std::setprecision(std::numeric_limits<double>::max_digits10);
  all<double,descriptors::D3Q19<descriptors::FORCE>>();
  all<double,descriptors::D3Q27<descriptors::FORCE>>();
  all<float,descriptors::D3Q19<descriptors::FORCE>>();
  all<float,descriptors::D3Q27<descriptors::FORCE>>();
}
