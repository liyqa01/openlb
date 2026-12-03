// SPDX-License-Identifier: GPL-2.0-or-later
#include "olb3D.h"
#include "dynamics/nrcsmDynamics.h"
#include "dynamics/velocityGradientPostProcessor3D.h"
#include <cassert>
#include <limits>

int main() {
  double g[9]={},nan=std::numeric_limits<double>::quiet_NaN(),inf=std::numeric_limits<double>::infinity();
  assert(olb::sgs::nrcsmViscosity(g,.05)==0);
  for(double c:{-1.,nan,inf})assert(std::isnan(olb::sgs::nrcsmViscosity(g,c)));
  g[1]=nan;assert(std::isnan(olb::sgs::nrcsmViscosity(g,0.)));
  g[1]=inf;assert(std::isnan(olb::sgs::nrcsmViscosity(g,.05)));
  // Independent polynomial derivatives: centered, one-sided and halfway walls.
  for(int mode=0;mode<6;++mode) {
    const auto derivative=olb::sgs::differentiateVelocity<double>([&](int offset) {
      const double x=offset,a=.7,b=-.2;
      int domain=1;double value=.3+a*x+b*x*x;
      if(mode==1){domain=offset<0?2:1;value=a*(x+.5)+b*(x+.5)*(x+.5);}
      if(mode==2){domain=offset>0?2:1;value=a*(.5-x)+b*(.5-x)*(.5-x);}
      if(mode==3&&offset<0)domain=0;
      if(mode==4&&offset>0)domain=0;
      if(mode==5){domain=offset==0?1:2;value=.4*(.25-x*x);}
      return olb::sgs::GradientSample<double>{value,domain};
    });
    const double expected=mode==1?.5:mode==2?-.5:mode==5?0.:.7;
    assert(std::abs(derivative.value-expected)<1e-14);
  }
#ifdef NRCSM_BAD_D2
  using D=olb::descriptors::D2Q9<olb::sgs::NrcsmReady,olb::sgs::NrcsmOmega,olb::sgs::NrcsmViscosity>;
  using DY=olb::NRCSMBGKdynamics<double,D>;
  olb::CellD<double,D> cell;olb::ParametersOfOperatorD<double,D,DY> p;
  DY().collide(cell,p);
#endif
}
