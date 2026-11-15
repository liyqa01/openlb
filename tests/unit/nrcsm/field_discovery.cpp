// SPDX-License-Identifier: GPL-2.0-or-later
#include "olb3D.h"
#include "olb3D.hh"
#include "dynamics/nrcsmPostProcessor3D.h"
#include <iostream>

template<typename D,bool FORCED>
bool check() {
  using namespace olb;
  using DY=std::conditional_t<FORCED,ForcedNRCSMBGKdynamics<double,D>,NRCSMBGKdynamics<double,D>>;
  const auto accessed=introspection::getFieldsAccessedByDynamics<double,D,DY>();
  bool viscosity=false,rate=false,ready=false,force=!FORCED;
  for(const auto& f:accessed) {
    viscosity|=f.name()==fields::name<Array<sgs::NrcsmViscosity>>();
    rate|=f.name()==fields::name<Array<sgs::NrcsmOmega>>();
    ready|=f.name()==fields::name<Array<sgs::NrcsmReady>>();
    force|=f.name()==fields::name<Array<descriptors::FORCE>>();
  }
  ConcreteBlockLattice<double,D,Platform::CPU_SISD> block(Vector<int,3>{2,2,2},1);
  block.setDynamics(block.getCellId({0,0,0}),meta::id<DY>{});
  auto cell=block.get(0,0,0);
  const bool initialized=cell.template getField<sgs::NrcsmReady>()==-1.;
  std::cout<<"DISCOVERY q="<<D::q<<" forced="<<FORCED<<" pass="<<(viscosity&&rate&&ready&&force&&initialized)<<'\n';
  return viscosity&&rate&&ready&&force&&initialized;
}
int main(int argc,char** argv) {
  olb::initialize(&argc,&argv,false,false);
  return check<olb::descriptors::D3Q19<>,false>()&&check<olb::descriptors::D3Q19<>,true>()
      &&check<olb::descriptors::D3Q27<>,false>()&&check<olb::descriptors::D3Q27<>,true>()?0:1;
}
