// SPDX-License-Identifier: GPL-2.0-or-later
// Local, serial validation of the standard OpenLB cumulant implementation.
#include "olb3D.h"
#include "olb3D.hh"
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#ifndef CUM_MODEL
#define CUM_MODEL K15
#endif

using T = double;
using Model = olb::cumulant::CUM_MODEL;
using D = olb::descriptors::D3Q27<olb::descriptors::FORCE,olb::descriptors::tag::CUM,
    olb::cumulant::ADVECTION_FLUX,olb::cumulant::ADVECTION_CORRECTION,olb::cumulant::FD_DOMAIN>;
using Kernel = olb::cum<D>;
using Cell = olb::CellD<T,D>;
using Tensor = Kernel::Tensor<T>;
using Dynamics = olb::CUMWithBulkDynamics<T,D,olb::momenta::BulkTuple,Model>;
using ForcedDynamics = olb::ForcedCUMWithBulkDynamics<T,D,olb::momenta::BulkTuple,Model>;
template <typename DY>
using Parameters = typename olb::StaticParametersD<T,D>::template include<typename DY::parameters>;

int canonical(int q) {
  return olb::descriptors::c<D>(q,0)+1 + 3*(olb::descriptors::c<D>(q,1)+1)
       + 9*(olb::descriptors::c<D>(q,2)+1);
}
void readTensor(Tensor& a) {
  for(int c=0;c<3;++c) for(int b=0;b<3;++b) for(int x=0;x<3;++x) std::cin>>a[x][b][c];
}
void printTensor(const Tensor& a) {
  for(int c=0;c<3;++c) for(int b=0;b<3;++b) for(int x=0;x<3;++x) std::cout<<a[x][b][c]<<'\n';
}
void readCell(Cell& cell) {
  T full[27];
  for(auto& value:full) std::cin>>value;
  for(int q=0;q<27;++q) cell[q]=full[canonical(q)]-olb::descriptors::t<T,D>(q);
}
void printCell(const Cell& cell) {
  T full[27];
  for(int q=0;q<27;++q) full[canonical(q)]=cell[q]+olb::descriptors::t<T,D>(q);
  for(T value:full) std::cout<<value<<'\n';
}
template <typename DY>
Parameters<DY> parameters(T w1,T w2,const T (&lambda)[3]) {
  Parameters<DY> params{};
  params.template set<olb::descriptors::OMEGA>(w1);
  if constexpr (DY::parameters::template contains<olb::collision::CUM_BULK_OMEGA>()) {
    params.template set<olb::collision::CUM_BULK_OMEGA>(w2);
  }
  if constexpr (DY::parameters::template contains<olb::collision::CUM_LIMITER>()) {
    params.template set<olb::collision::CUM_LIMITER>({lambda[0],lambda[1],lambda[2]});
  }
  return params;
}
void equilibrium(Cell& cell,T rho,const T (&u)[3]) {
  for(int q=0;q<27;++q) {
    T value=rho;
    for(int d=0;d<3;++d) {
      const int c=olb::descriptors::c<D>(q,d);
      value*=c ? (T(1)/3+u[d]*u[d]+c*u[d])/2 : T(2)/3-u[d]*u[d];
    }
    cell[q]=value-olb::descriptors::t<T,D>(q);
  }
}

void shearWave() {
  int nx,steps;
  T omega,advection;
  std::cin>>nx>>steps>>omega>>advection;
  const int ny=3,nz=3;
  const T pi=std::acos(T(-1)), k=2*pi/nx, amplitude=T(0.001);
  const T lambda[3]={T(0.01),T(0.01),T(0.01)};
  Dynamics dynamics;
  auto params=parameters<Dynamics>(omega,T(1),lambda);
  std::vector<Cell> cells(nx*ny*nz),next(cells.size());
  auto index=[&](int x,int y,int z){return x+nx*(y+ny*z);};
  for(int z=0;z<nz;++z) for(int y=0;y<ny;++y) for(int x=0;x<nx;++x) {
    const T u[3]={advection,amplitude*std::sin(k*x),T(0)};
    equilibrium(cells[index(x,y,z)],T(1),u);
  }
  auto observe=[&]() {
    T sine=0,cosine=0,mass=0;
    for(int z=0;z<nz;++z) for(int y=0;y<ny;++y) for(int x=0;x<nx;++x) {
      T rho,u[3];
      typename Dynamics::MomentaF().computeRhoU(cells[index(x,y,z)],rho,u);
      mass+=rho;
      sine+=u[1]*std::sin(k*x);
      cosine+=u[1]*std::cos(k*x);
    }
    return std::array<T,3>{2*std::hypot(sine,cosine)/cells.size(),mass,std::atan2(-cosine,sine)};
  };
  const auto initial=observe();
  std::array<T,3> start=initial;
  constexpr int skip=50;
  for(int step=1;step<=steps;++step) {
    if constexpr(Model::advectionCorrection) {
      // Same-time preparation, then periodic differences; never update q in place
      // during collision. SuperLattice coverage is in integration.cpp.
      for(auto& cell:cells) {
        T rho,u[3],flux[3];
        typename Dynamics::MomentaF().computeRhoU(cell,rho,u);
        Kernel::computeAdvectionFlux(cell,rho,u,omega,T(1),flux);
        cell.template setField<olb::cumulant::ADVECTION_FLUX>({flux[0],flux[1],flux[2]});
      }
      for(int z=0;z<nz;++z) for(int y=0;y<ny;++y) for(int x=0;x<nx;++x) {
        auto flux=[&](int xx,int yy,int zz,int d) {
          return cells[index((xx+nx)%nx,(yy+ny)%ny,(zz+nz)%nz)].template getField<olb::cumulant::ADVECTION_FLUX>()[d];
        };
        cells[index(x,y,z)].template setField<olb::cumulant::ADVECTION_CORRECTION>({
          (flux(x+1,y,z,0)-flux(x-1,y,z,0))/2,
          (flux(x,y+1,z,1)-flux(x,y-1,z,1))/2,
          (flux(x,y,z+1,2)-flux(x,y,z-1,2))/2});
      }
    }
    for(auto& cell:cells) dynamics.collide(cell,params);
    for(int z=0;z<nz;++z) for(int y=0;y<ny;++y) for(int x=0;x<nx;++x) {
      for(int q=0;q<27;++q) {
        const int sx=(x-olb::descriptors::c<D>(q,0)+nx)%nx;
        const int sy=(y-olb::descriptors::c<D>(q,1)+ny)%ny;
        const int sz=(z-olb::descriptors::c<D>(q,2)+nz)%nz;
        next[index(x,y,z)][q]=cells[index(sx,sy,sz)][q];
      }
    }
    cells.swap(next);
    if(step==skip) start=observe();
  }
  const auto finish=observe();
  const T viscosity=-std::log(finish[0]/start[0])/((steps-skip)*k*k);
  for(T value:{(T(1)/omega-T(0.5))/3,viscosity,initial[0],start[0],finish[0],
               initial[1],finish[1],start[2],finish[2]}) std::cout<<value<<'\n';
}

int main(int argc,char** argv) {
  std::cout<<std::scientific<<std::setprecision(17);
  if(argc!=2) return 2;
  const std::string operation=argv[1];
  if(operation=="wave") {shearWave();return 0;}
  if(operation=="api_equilibrium") {
    T rho,u[3],w1,w2,lambda[3];
    std::cin>>rho;for(auto& v:u)std::cin>>v;
    std::cin>>w1>>w2;for(auto& v:lambda)std::cin>>v;
    Cell cell;T fEq[27];
    cell.setField<olb::descriptors::FORCE>({0,0,0});
    cell.setField<olb::cumulant::ADVECTION_CORRECTION>({0,0,0});
    typename Dynamics::EquilibriumF().compute(cell,rho,u,fEq);
    for(int q=0;q<27;++q)cell[q]=fEq[q];
    printCell(cell);
    Dynamics dynamics;auto params=parameters<Dynamics>(w1,w2,lambda);
    dynamics.collide(cell,params);printCell(cell);
  } else if(operation=="parameters" || operation=="model_parameters") {
    T w1,w2;std::cin>>w1>>w2;
    auto p=Kernel::parameterizationDiffusion(w1,w2);
    if constexpr(!Model::optimizedDiffusion) {
      if(operation=="model_parameters") p={};
    }
    for(T value:{p.omega3,p.omega4,p.omega5,p.A,p.B}) std::cout<<value<<'\n';
  } else if(operation=="transform") {
    Cell cell;readCell(cell);
    T u[3];for(auto& value:u) std::cin>>value;
    Tensor K,C;
    Kernel::forwardFunctionToMoment(cell,u,K);
    T rho,raw[3];typename Dynamics::MomentaF().computeRhoU(cell,rho,raw);
    Kernel::forwardMomentToCumulant(rho-T(1),rho,K,C);
    printTensor(K);printTensor(C);
    Kernel::backwardCumulantToMoment(rho-T(1),rho,K,C);
    printTensor(K);
    Kernel::backwardMomentToFunction(cell,u,K);
    printCell(cell);
  } else if(operation=="relax" || operation=="corrected_relax") {
    T rho,u[3],w1,w2,lambda[3];
    std::cin>>rho;for(auto& value:u) std::cin>>value;
    std::cin>>w1>>w2;for(auto& value:lambda) std::cin>>value;
    Tensor K,C;readTensor(K);readTensor(C);
    T h[3]={0,0,0};
    if(operation=="corrected_relax") for(auto& value:h) std::cin>>value;
    olb::cumulant::Coefficients<T> p;
    if constexpr(Model::optimizedDiffusion) p=Kernel::parameterizationDiffusion(w1,w2);
    Kernel::collisionCumulant<Model>(rho,u,w1,w2,p,lambda,K,C,h);
    printTensor(C);
  } else if(operation=="collide" || operation=="force" || operation=="default"
            || operation=="corrected_collide" || operation=="corrected_force") {
    T w1,w2,lambda[3],g[3];
    std::cin>>w1>>w2;
    for(auto& value:lambda) std::cin>>value;
    for(auto& value:g) std::cin>>value;
    Cell cell;readCell(cell);
    if constexpr(Model::advectionCorrection) {
      T h[3]={0,0,0};
      if(operation=="corrected_collide" || operation=="corrected_force") for(auto& value:h) std::cin>>value;
      cell.template setField<olb::cumulant::ADVECTION_CORRECTION>({h[0],h[1],h[2]});
    }
    cell.setField<olb::descriptors::FORCE>({g[0],g[1],g[2]});
    olb::CellStatistic<T> statistic;
    if(operation=="force" || operation=="corrected_force") {
      ForcedDynamics dynamics;
      auto params=parameters<ForcedDynamics>(w1,w2,lambda);
      statistic=dynamics.collide(cell,params);
    } else if(operation=="default") {
      using Default=olb::CUMdynamics<T,D,olb::momenta::BulkTuple,Model>;
      Default dynamics;
      auto params=parameters<Default>(w1,w2,lambda);
      statistic=dynamics.collide(cell,params);
    } else {
      Dynamics dynamics;
      auto params=parameters<Dynamics>(w1,w2,lambda);
      statistic=dynamics.collide(cell,params);
    }
    printCell(cell);
    std::cout<<statistic.rho<<'\n'<<statistic.uSqr<<'\n';
  } else if(operation=="compatibility") {
    // Existing descriptors do not need any of the KF3 fields.
    using LegacyD=olb::descriptors::D3Q27<olb::descriptors::tag::CUM>;
    using LegacyDynamics=olb::CUMdynamics<T,LegacyD>;
    olb::CellD<T,LegacyD> legacyCell;
    for(int q=0;q<27;++q) legacyCell[q]=T(0);
    typename olb::StaticParametersD<T,LegacyD>::template include<typename LegacyDynamics::parameters> legacyParams;
    legacyParams.template set<olb::descriptors::OMEGA>(T(1.9));
    auto legacyStat=LegacyDynamics().collide(legacyCell,legacyParams);
    if(legacyStat.rho!=T(1) || legacyStat.uSqr!=T(0)) return 5;
    // Instantiate the previous APIs and their parameter types, without new models.
    using Default=olb::CUMdynamics<T,D>;
    using DefaultForce=olb::ForcedCUMdynamics<T,D>;
    using OldBulk=olb::collision::CUMWithBulk::type<D,olb::momenta::BulkTuple,olb::equilibria::SecondOrder>;
    using Old=olb::collision::CUM::type<D,olb::momenta::BulkTuple,olb::equilibria::SecondOrder>;
    static_assert(Default::parameters::size==1);
    Default defaultDynamics;DefaultForce forcedDynamics;Old old;OldBulk oldBulk;
    std::cout<<defaultDynamics.getName()<<'\n'<<forcedDynamics.getName()<<'\n';
    T u[3]={0.02,-0.03,0.01},rho=1.013,moments[27];Cell cell;
    const T lambda[3]={0.01,0.02,0.03};
    equilibrium(cell,rho,u);
    Kernel::computeMomenta(moments,cell,u);
    Kernel::computePopulations(moments,cell,u);
    for(int q=0;q<27;++q) if(moments[q]!=cell[q]) return 4;
    auto p=parameters<Default>(T(1.9),T(1),lambda);
    auto pb=parameters<Dynamics>(T(1.9),T(1),lambda);
    // In a K17L binary pb has a limiter too; it is irrelevant for the legacy K15 collision.
    old.apply(cell,p);oldBulk.apply(cell,pb);
  } else return 2;
  return std::cin.fail() ? 3 : 0;
}
