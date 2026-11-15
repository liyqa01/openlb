// SPDX-License-Identifier: GPL-2.0-or-later
#include "olb3D.h"
#include "olb3D.hh"
#include "dynamics/nrcsmDynamics.h"
#include <iostream>
#include <limits>

template<typename D,bool FORCED>bool check() {
  using namespace olb;using T=double;
  using DY=std::conditional_t<FORCED,ForcedNRCSMBGKdynamics<T,D>,NRCSMBGKdynamics<T,D>>;
  CellD<T,D> cell;ParametersOfOperatorD<T,D,DY> parameters;
  const T inf=std::numeric_limits<T>::infinity(),nan=std::numeric_limits<T>::quiet_NaN();
  int rejected=0;
  for(T molecular:{T(0),T(-1),T(2),inf,nan})for(T ready:{T(0),T(1)}) {
    try {
      parameters.template set<descriptors::OMEGA>(molecular);
      parameters.template set<collision::LES::NRCSM_C>(.05);
      cell.template setField<sgs::NrcsmReady>(ready);
      cell.template setField<sgs::NrcsmViscosity>(0.);
      cell.template setField<sgs::NrcsmOmega>(1.7);
      DY().collide(cell,parameters);
    }catch(const std::exception&){++rejected;}
  }
  for(T viscosity:{T(-1),inf,nan}) {
    try {
      parameters.template set<descriptors::OMEGA>(1.7);
      cell.template setField<sgs::NrcsmReady>(1.);
      cell.template setField<sgs::NrcsmViscosity>(viscosity);
      cell.template setField<sgs::NrcsmOmega>(1.7);
      DY().collide(cell,parameters);
    }catch(const std::exception&){++rejected;}
  }
  std::cout<<"INVALID_PARAMETER q="<<D::q<<" forced="<<FORCED<<" rejected="<<rejected<<"/13\n";
  return rejected==13;
}
int main(int argc,char**argv) {
  olb::initialize(&argc,&argv,false,false);
  using D19=olb::descriptors::D3Q19<olb::descriptors::FORCE,olb::sgs::NrcsmReady,
    olb::sgs::NrcsmOmega,olb::sgs::NrcsmViscosity>;
  using D27=olb::descriptors::D3Q27<olb::descriptors::FORCE,olb::sgs::NrcsmReady,
    olb::sgs::NrcsmOmega,olb::sgs::NrcsmViscosity>;
  return check<D19,false>()&&check<D19,true>()&&check<D27,false>()&&check<D27,true>()?0:1;
}
