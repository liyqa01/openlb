// SPDX-License-Identifier: GPL-2.0-or-later
// Bounded test instrumentation only: bracket the installed preparation task.
#include "olb3D.h"
#include "olb3D.hh"
#include "dynamics/nrcsmPostProcessor3D.h"
#include <chrono>
#include <iomanip>
#include <iostream>

template<int Q>void profile() {
  using namespace olb;using T=double;
  using D=std::conditional_t<Q==19,descriptors::D3Q19<descriptors::FORCE,
    descriptors::VELO_GRAD,sgs::GradientVelocity,sgs::GradientDomain,
    sgs::NrcsmViscosity,sgs::NrcsmOmega,sgs::NrcsmReady>,
    descriptors::D3Q27<descriptors::FORCE,descriptors::VELO_GRAD,
    sgs::GradientVelocity,sgs::GradientDomain,sgs::NrcsmViscosity,
    sgs::NrcsmOmega,sgs::NrcsmReady>>;
  using DY=ForcedNRCSMBGKdynamics<T,D>;constexpr int n=16,steps=16;
  CuboidDecomposition<T,3> cuboids({0,0,0},1.,{n,n,n},4);
  cuboids.setPeriodicity({true,true,true});HeuristicLoadBalancer<T> load(cuboids);
  SuperGeometry<T,3> geometry(cuboids,load,2);
  for(int b=0;b<load.size();++b)geometry.getBlockGeometry(b).forCoreSpatialLocations(
    [&](LatticeR<3> p){geometry.getBlockGeometry(b).set(p,1);});
  geometry.communicate();SuperLattice<T,D> lattice(cuboids,load,2);
  lattice.setUnitConverter(1.,1.,T(n),.02,(1/1.7-.5)/3,1.);lattice.setStatisticsOff();
  lattice.template defineDynamics<DY>(geometry,1);
  lattice.template setParameter<descriptors::OMEGA>(1.7);
  lattice.template setParameter<collision::LES::NRCSM_C>(.05);
  int step=0;T preparation=0,total=0;
  std::chrono::steady_clock::time_point beginPreparation;
  lattice.template addCustomTask<stage::PreCollide>([&]{beginPreparation=std::chrono::steady_clock::now();});
  sgs::installNrcsm<DY>(lattice,geometry,{1});
  lattice.template addCustomTask<stage::PreCollide>([&]{if(step>=2)preparation+=std::chrono::duration<T>(std::chrono::steady_clock::now()-beginPreparation).count();});
  for(int b=0;b<load.size();++b)lattice.getBlock(b).forCoreSpatialLocations([&](LatticeR<3> p){
    auto cell=lattice.getBlock(b).get(p);auto r=geometry.getBlockGeometry(b).getPhysR(p);const T pi=std::acos(T(-1));
    T x=2*pi*r[0]/n,y=2*pi*r[1]/n,z=2*pi*r[2]/n;
    T u[3]={.012*std::sin(x)*std::cos(y),.008*std::sin(y)*std::cos(z),.01*std::sin(z)*std::cos(x)};
    cell.template setField<descriptors::FORCE>({T(2e-6),T(0),T(0)});cell.iniEquilibrium(1.,u);
  });
  lattice.initialize();
  for(step=0;step<steps;++step){if(step==3)lattice.template setParameter<descriptors::OMEGA>(1.8);
    auto before=std::chrono::steady_clock::now();lattice.collideAndStream();
    if(step>=2)total+=std::chrono::duration<T>(std::chrono::steady_clock::now()-before).count();}
  T remaining=total-preparation;
#ifdef PARALLEL_MODE_MPI
  singleton::mpi().reduceAndBcast(total,MPI_MAX);singleton::mpi().reduceAndBcast(preparation,MPI_MAX);
  singleton::mpi().reduceAndBcast(remaining,MPI_MAX);
#endif
  if(singleton::mpi().isMainProcessor())std::cout<<std::setprecision(17)
    <<"PROFILE {\"q\":"<<Q<<",\"total_seconds\":"<<total
    <<",\"preparation_seconds\":"<<preparation<<",\"remaining_seconds\":"<<remaining<<"}\n";
}
int main(int argc,char** argv) {
  olb::initialize(&argc,&argv,false,false);
  if(argc!=2)return 2;
  if(std::stoi(argv[1])==19)profile<19>();else if(std::stoi(argv[1])==27)profile<27>();else return 2;
}
