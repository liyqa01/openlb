// SPDX-License-Identifier: GPL-2.0-or-later
// Shared lattice hooks must preserve standard non-Cumulant Dynamics.
#include "olb3D.h"
#include "olb3D.hh"
#include <fstream>
#include <iomanip>
#include <string>
using T=double;
using D=olb::descriptors::D3Q19<olb::descriptors::FORCE,olb::descriptors::tag::MRT>;
template<class DY> int run(const std::string& output,int blocks,bool shear,bool forced) {
  using namespace olb;
  CuboidDecomposition<T,3> cuboids({0,0,0},T(1),{16,8,8},blocks);
  cuboids.setPeriodicity({true,true,true});HeuristicLoadBalancer<T> load(cuboids);
  SuperGeometry<T,3> geometry(cuboids,load,2);
  for(int b=0;b<load.size();++b)geometry.getBlockGeometry(b).forCoreSpatialLocations([&](LatticeR<3> p){geometry.getBlockGeometry(b).set(p,1);});
  geometry.communicate();SuperLattice<T,D> lattice(cuboids,load,2);
  lattice.setUnitConverter(T(1),T(1),T(16),T(.04),T(1./18),T(1));lattice.setStatisticsOff();
  lattice.template defineDynamics<DY>(geometry,1);
  // omega=1 is an optimized-Cumulant pole, but is valid for these Dynamics.
  lattice.template setParameter<descriptors::OMEGA>(T(1));
  lattice.template setParameter<collision::LES::SMAGORINSKY>(T(.16));
  const T force[3]={forced?1e-7:0,forced?-2e-7:0,forced?3e-7:0};
  auto each=[&](auto f){for(int b=0;b<load.size();++b){auto& block=lattice.getBlock(b);auto& geo=geometry.getBlockGeometry(b);
    block.forCoreSpatialLocations([&](LatticeR<3> p){auto cell=block.get(p);f(cell,geo.getPhysR(p));});}};
  each([&](auto& cell,auto r){T u[3]={.02-force[0]/2,-.01-force[1]/2,.015-force[2]/2};
    if(shear)u[1]+=.001*std::sin(2*std::acos(T(-1))*r[0]/16);
    cell.template setField<descriptors::FORCE>({force[0],force[1],force[2]});
    cell.iniEquilibrium(T(1.03),u);
  });
  lattice.initialize();T initialU[3]={};
  each([&](auto& cell,auto){T rho;typename DY::MomentaF().computeRhoU(cell,rho,initialU);});
  for(int step=0;step<12;++step)lattice.collideAndStream();
  std::ofstream out(output+".rank"+std::to_string(singleton::mpi().getRank())+".csv");out<<std::setprecision(17);
  T maximum=0;each([&](auto& cell,auto r){T rho,u[3];typename DY::MomentaF().computeRhoU(cell,rho,u);
    if(!std::isfinite(rho)||!std::isfinite(u[0]))throw std::runtime_error("non-CUM nonfinite output");
    if(!shear){maximum=std::max(maximum,std::fabs(rho-1.03));for(int d=0;d<3;++d){T expected=initialU[d]+12*force[d];maximum=std::max(maximum,std::fabs(u[d]-expected));}}
    out<<r[0]<<','<<r[1]<<','<<r[2];for(int q=0;q<19;++q)out<<','<<cell[q];out<<'\n';});
  if(maximum>2e-12)throw std::runtime_error("non-CUM uniform fixed point/force regression");
  std::cout<<"NON_CUM_PASS max_uniform_error="<<maximum<<'\n';return 0;
}
int main(int argc,char** argv){olb::initialize(&argc,&argv,false,false);
  if(argc!=5)return 3;const std::string model=argv[1],output=argv[2];int blocks=std::stoi(argv[3]);bool shear=std::stoi(argv[4]);
  try{if(model=="BGK")return run<olb::BGKdynamics<T,D>>(output,blocks,shear,false);
    if(model=="ForcedBGK")return run<olb::ForcedBGKdynamics<T,D>>(output,blocks,shear,true);
    if(model=="RLB")return run<olb::RLBdynamics<T,D>>(output,blocks,shear,false);
    if(model=="MRT")return run<olb::MRTdynamics<T,D>>(output,blocks,shear,false);
    if(model=="SmagorinskyBGK")return run<olb::SmagorinskyBGKdynamics<T,D>>(output,blocks,shear,false);
  }catch(const std::exception& error){std::cerr<<error.what()<<'\n';if(olb::singleton::mpi().getSize()>1)olb::singleton::exit(2);return 2;}
  return 3;
}
