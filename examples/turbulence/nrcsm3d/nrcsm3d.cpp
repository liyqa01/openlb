// SPDX-License-Identifier: GPL-2.0-or-later
// Bounded periodic example: gradient NRCSM with Guo-forced BGK.
#include "olb3D.h"
#include "olb3D.hh"
#include "dynamics/nrcsmPostProcessor3D.h"
#include <cmath>
#include <iostream>

int main(int argc,char** argv) {
  using namespace olb;using T=double;
  using D=descriptors::D3Q19<descriptors::FORCE>;
  using DY=ForcedNRCSMBGKdynamics<T,D>;
  initialize(&argc,&argv,false,false);
  const int n=16,steps=argc>1?std::stoi(argv[1]):20;
  if(steps<1||steps>40)return 2;
  const T coefficient=argc>2?std::stod(argv[2]):.05;
  CuboidDecomposition<T,3> cuboids({0,0,0},1.,{n,n,n},4);
  cuboids.setPeriodicity({true,true,true});HeuristicLoadBalancer<T> load(cuboids);
  SuperGeometry<T,3> geometry(cuboids,load,2);
  for(int b=0;b<load.size();++b)geometry.getBlockGeometry(b).forCoreSpatialLocations(
    [&](LatticeR<3> p){geometry.getBlockGeometry(b).set(p,1);});
  geometry.communicate();SuperLattice<T,D> lattice(cuboids,load,2);
  lattice.setUnitConverter(1.,1.,T(n),.02,(1/1.7-.5)/3,1.);
  lattice.template defineDynamics<DY>(geometry,1);
  lattice.template setParameter<descriptors::OMEGA>(1.7); // molecular rate
  lattice.template setParameter<collision::LES::NRCSM_C>(coefficient);
  sgs::installNrcsm<DY>(lattice,geometry,{1}); // registers the PreCollide task
  for(int b=0;b<load.size();++b)lattice.getBlock(b).forCoreSpatialLocations([&](LatticeR<3> p){
    auto cell=lattice.getBlock(b).get(p);auto r=geometry.getBlockGeometry(b).getPhysR(p);
    const T pi=std::acos(T(-1));T u[3]={.01*std::sin(2*pi*r[1]/n),
      .006*std::sin(2*pi*r[2]/n),.008*std::sin(2*pi*r[0]/n)};
    cell.template setField<descriptors::FORCE>({T(1e-7),T(0),T(0)});
    // The abstract Cell API takes physical u and shifts it by -a/2 itself.
    cell.iniEquilibrium(1.,u);
  });
  lattice.initialize();
  for(int step=0;step<steps;++step)lattice.collideAndStream();
  if(singleton::mpi().isMainProcessor())std::cout<<"NRCSM example completed "<<steps<<" steps\n";
}
