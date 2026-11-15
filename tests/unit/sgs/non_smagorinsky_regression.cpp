// SPDX-License-Identifier: GPL-2.0-or-later
// Before/after control: BGK, Guo BGK, unforced Smagorinsky, WALE and baseline CUM.
#include "olb3D.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
using namespace olb;
template<typename T,typename D,typename DY>void run(const char* name){
 for(int state=0;state<24;++state){CellD<T,D> cell;
  for(int q=0;q<D::q;++q)cell[q]=T(.0001*std::sin(.31*(state+1)*(q+1)));
  cell.template setField<descriptors::FORCE>({T(1e-6),T(-2e-6),T(3e-6)});
  FieldD<T,D,descriptors::VELO_GRAD> g;for(int i=0;i<9;++i)g[i]=T(.01*std::sin(i+state+.3));cell.template setField<descriptors::VELO_GRAD>(g);
  for(int step=0;step<3;++step){ParametersOfOperatorD<T,D,DY> p;p.template set<descriptors::OMEGA>(T(1.3+.01*state));
   if constexpr(DY::parameters::template contains<collision::LES::SMAGORINSKY>())p.template set<collision::LES::SMAGORINSKY>(T(.16));
   auto stats=typename DY::CollisionO{}.apply(cell,p);std::cout<<name<<' '<<sizeof(T)<<' '<<D::q<<' '<<state<<' '<<step;
   for(int q=0;q<D::q;++q){if(!std::isfinite(cell[q]))throw std::runtime_error("nonfinite regression population");std::cout<<' '<<cell[q];}
   std::cout<<' '<<stats.rho<<' '<<stats.uSqr<<' '<<T(p.template get<descriptors::OMEGA>())<<'\n';
  }
 }
}
template<typename T,typename D>void standard(){run<T,D,BGKdynamics<T,D>>("BGK");run<T,D,ForcedBGKdynamics<T,D>>("GuoBGK");run<T,D,SmagorinskyBGKdynamics<T,D>>("Smagorinsky");run<T,D,WALEBGKdynamics<T,D>>("WALE");}
template<typename T>void all(){using D19=descriptors::D3Q19<descriptors::FORCE,descriptors::VELO_GRAD>;using D27=descriptors::D3Q27<descriptors::tag::CUM,descriptors::FORCE,descriptors::VELO_GRAD>;standard<T,D19>();standard<T,D27>();
#ifdef SMAG_CONTROL_CUM
 run<T,D27,CUMdynamics<T,D27>>("baseline_CUM");
#endif
}
int main(){std::cout<<std::hexfloat<<std::setprecision(std::numeric_limits<double>::max_digits10);all<float>();all<double>();}
