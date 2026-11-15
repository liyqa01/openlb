// SPDX-License-Identifier: GPL-2.0-or-later
// Exact uniform Guo acceleration in the actual cell-parameter-copy path.
#include "olb3D.h"
#include "olb3D.hh"
#include <iostream>
#include <iomanip>
using T=double;
using D=olb::descriptors::D3Q27<olb::descriptors::FORCE>;
using DY=olb::SmagorinskyForcedBGKdynamics<T,D>;
int main(int argc,char**argv){olb::initialize(&argc,&argv,false,false);using namespace olb;
 CuboidDecomposition<T,3> cuboids({0,0,0},1.,{8,8,8},4);cuboids.setPeriodicity({true,true,true});HeuristicLoadBalancer<T> load(cuboids);SuperGeometry<T,3> geo(cuboids,load,2);
 for(int b=0;b<load.size();++b){auto&g=geo.getBlockGeometry(b);g.forCoreSpatialLocations([&](LatticeR<3>p){g.set(p,1);});}geo.communicate();SuperLattice<T,D> lattice(cuboids,load,2);lattice.setUnitConverter(1.,1.,8.,.03,(1/1.6-.5)/3,1.);lattice.setStatisticsOff();lattice.defineDynamics<DY>(geo,1);lattice.setParameter<descriptors::OMEGA>(1.6);lattice.setParameter<collision::LES::SMAGORINSKY>(.16);
 const T initial[3]={.03,.02,-.01},force[3]={.001,-.0005,.0003};
 auto each=[&](auto function){for(int b=0;b<load.size();++b){auto&block=lattice.getBlock(b);block.forCoreSpatialLocations([&](LatticeR<3>p){auto cell=block.get(p);function(cell);});}};
 each([&](auto&cell){cell.template setField<descriptors::FORCE>({force[0],force[1],force[2]});for(int q=0;q<27;++q){T cu=0,ca=0,uu=0,ua=0;for(int j=0;j<3;++j){T c=descriptors::c<D>(q,j);cu+=c*initial[j];ca+=c*force[j];uu+=initial[j]*initial[j];ua+=initial[j]*force[j];}cell[q]=descriptors::t<T,D>(q)*(3*cu+4.5*cu*cu-1.5*uu)-.5*descriptors::t<T,D>(q)*(3*(ca-ua)+9*cu*ca);}});lattice.initialize();
 T error=0,omegaError=0;for(int step=0;step<12;++step){const T wm=step<6?1.6:1.7;lattice.setParameter<descriptors::OMEGA>(wm);lattice.collideAndStream();for(int b=0;b<load.size();++b)omegaError=std::max(omegaError,std::abs(DY().getParameters(lattice.getBlock(b)).template get<descriptors::OMEGA>()-wm));each([&](auto&cell){T rho,u[3];DY::MomentaF().computeRhoU(cell,rho,u);error=std::max(error,std::abs(rho-1.));for(int j=0;j<3;++j)error=std::max(error,std::abs(u[j]-initial[j]-(step+1)*force[j]));
 // Explicit evaluator witnesses zero SGS without mutating shared parameters.
 using M=momenta::ForcedWithStress<momenta::BulkTuple>;using E=collision::detail::SmagorinskyEffectiveOmega<collision::BGK,D,M,equilibria::SecondOrder>;
 ParametersOfOperatorD<T,D,DY> p;p.set<descriptors::OMEGA>(wm);p.set<collision::LES::SMAGORINSKY>(.16);error=std::max(error,std::abs(E{}.computeEffectiveOmega(cell,p)-wm));});}
#ifdef PARALLEL_MODE_MPI
 singleton::mpi().reduceAndBcast(error,MPI_MAX);singleton::mpi().reduceAndBcast(omegaError,MPI_MAX);
#endif
 if(singleton::mpi().isMainProcessor())std::cout<<std::setprecision(17)<<"SMAG_RUNTIME error="<<error<<" shared_omega_error="<<omegaError<<"\n";return error<1e-13&&omegaError==0?0:1;
}
