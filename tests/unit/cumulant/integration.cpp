// SPDX-License-Identifier: GPL-2.0-or-later
// Real SuperLattice lifecycle, static walls, forced momenta and block/rank halos.
#include "olb3D.h"
#include "olb3D.hh"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

using T=double;
using D=olb::descriptors::D3Q27<olb::descriptors::FORCE,olb::descriptors::tag::CUM,
  olb::cumulant::ADVECTION_FLUX,olb::cumulant::ADVECTION_CORRECTION,olb::cumulant::FD_DOMAIN>;

template <typename CELL>
void initial(CELL& cell,const T (&u)[3],T rho,T stress) {
  for (int q=0; q<27; ++q) {
    T f=rho;
    for (int d=0;d<3;++d) {
      int c=olb::descriptors::c<D>(q,d);
      f*=c ? (T(1)/3+u[d]*u[d]+c*u[d])/2 : T(2)/3-u[d]*u[d];
    }
    const int cx=olb::descriptors::c<D>(q,0),cy=olb::descriptors::c<D>(q,1);
    cell[q]=f-olb::descriptors::t<T,D>(q)
      +stress*olb::descriptors::t<T,D>(q)*(cx*cx-cy*cy);
  }
}

template <typename MODEL>
void simulate(int blocks,int steps,const std::string& kind,bool forced,const std::string& prefix) {
  using namespace olb;
  using DY=ForcedCUMWithBulkDynamics<T,D,momenta::BulkTuple,MODEL>;
  const bool apiEquilibrium=(kind=="api_equilibrium");
  const bool periodic=(kind=="periodic" || kind=="equilibrium" || kind=="duplicate_setup" || apiEquilibrium);
  const int nx=12,ny=kind=="thin1" || kind=="unsupported" ? 3 : kind=="thin2" ? 4 : 8,nz=6;
  CuboidDecomposition<T,3> cuboids({0,0,0},T(1),{nx,ny,nz},blocks);
  cuboids.setPeriodicity({periodic,periodic,periodic});
  HeuristicLoadBalancer<T> load(cuboids);
  SuperGeometry<T,3> geometry(cuboids,load,2);
  // Populate geometry directly, including only actual core nodes.
  for(int iC=0;iC<load.size();++iC) {
    auto& geo=geometry.getBlockGeometry(iC);
    geo.forCoreSpatialLocations([&](LatticeR<3> loc) {
      auto r=geo.getPhysR(loc);
      bool wall=!periodic && (r[0]<0.5 || r[0]>nx-1.5 || r[1]<0.5 || r[1]>ny-1.5 || r[2]<0.5 || r[2]>nz-1.5);
      geo.set(loc,wall ? 2 : 1);
    });
  }
  geometry.communicate();
  SuperLattice<T,D> lattice(cuboids,load,2);
  // Mandatory OpenLB metadata; this test evolves entirely in lattice units.
  lattice.setUnitConverter(T(1),T(1),T(nx),T(0.05),
                          (T(1)/T(1.9)-T(0.5))/T(3),T(1));
  lattice.template defineDynamics<NoDynamics>(geometry,0);
  lattice.template defineDynamics<BounceBack>(geometry,2);
  lattice.template defineDynamics<DY>(geometry,1);
  lattice.setStatisticsOff();
  for(int iC=0;iC<load.size();++iC) {
    auto& block=lattice.getBlock(iC);
    block.forCoreSpatialLocations([&](LatticeR<3> loc) {
      auto cell=block.get(loc);
      const auto r=geometry.getBlockGeometry(iC).getPhysR(loc);
      const bool fluid=geometry.getBlockGeometry(iC).getMaterial(loc)==1;
      const T pi=std::acos(T(-1));
      const T u[3]={fluid ? T(0.03)+T(0.01)*std::sin(2*pi*r[0]/nx) : 0,
                    fluid ? -T(0.02)+T(0.008)*std::cos(2*pi*r[1]/ny) : 0,
                    fluid ? T(0.015)*std::sin(2*pi*r[2]/nz) : 0};
      const T uniform[3]={0.03,-0.02,0.01};
      initial(cell,kind=="equilibrium" ? uniform : u,T(1),
              fluid && kind!="equilibrium" ? T(0.002)*std::cos(2*pi*(r[0]/nx+r[1]/ny+r[2]/nz)) : T(0));
      const T active=fluid && forced ? T(1) : T(0);
      cell.template setField<descriptors::FORCE>({active*T(2e-5),-active*T(1e-5),active*T(3e-5)});
      // Sentinel proves that local models neither read nor overwrite KF3 fields.
      if constexpr(!MODEL::advectionCorrection) {
        cell.template setField<cumulant::ADVECTION_FLUX>({7,8,9});
        cell.template setField<cumulant::ADVECTION_CORRECTION>({11,12,13});
      }
      if (apiEquilibrium) {
        const T apiU[3]={0.13,-0.07,0.04};
        cell.iniEquilibrium(T(1.03),apiU);
      }
    });
  }
  lattice.template setParameter<descriptors::OMEGA>(T(1.9));
  lattice.template setParameter<collision::CUM_BULK_OMEGA>(T(1.05));
  if constexpr(MODEL::limited) lattice.template setParameter<collision::CUM_LIMITER>({0.01,0.02,0.03});
  if constexpr(cumulant::usesGR<MODEL>) lattice.template setParameter<collision::CUM_GR_COEFFICIENT>(T(13));
  if constexpr(MODEL::advectionCorrection) {
    cumulant::installAdvectionCorrection<DY>(lattice,geometry,{1},kind=="unsupported" ? std::vector<int>{} : std::vector<int>{2});
  }
  if constexpr(MODEL::advectionCorrection) {
    if(kind=="duplicate_setup") cumulant::installAdvectionCorrection<DY>(lattice,geometry,{1});
  }
  lattice.initialize();
  if constexpr(MODEL::advectionCorrection) cumulant::prepareAdvectionCorrection<DY>(lattice);
  std::ofstream out(prefix+".rank"+std::to_string(singleton::mpi().getRank())+".txt");
  out<<std::scientific<<std::setprecision(17);
  auto dump=[&](int step) {
    lattice.setProcessingContext(ProcessingContext::Evaluation);
    for(int iC=0;iC<load.size();++iC) {
      auto& block=lattice.getBlock(iC);
      block.forCoreSpatialLocations([&](LatticeR<3> loc) {
        auto cell=block.get(loc);
        const auto r=geometry.getBlockGeometry(iC).getPhysR(loc);
        out<<step<<' '<<int(std::round(r[0]))<<' '<<int(std::round(r[1]))<<' '<<int(std::round(r[2]))<<' '
           <<geometry.getBlockGeometry(iC).getMaterial(loc);
        T f[27];
        for(int q=0;q<27;++q) {
          int idx=descriptors::c<D>(q,0)+1+3*(descriptors::c<D>(q,1)+1)+9*(descriptors::c<D>(q,2)+1);
          f[idx]=cell[q]+descriptors::t<T,D>(q);
        }
        for(T value:f) out<<' '<<value;
        for(T value:cell.template getField<cumulant::ADVECTION_FLUX>()) out<<' '<<value;
        for(T value:cell.template getField<cumulant::ADVECTION_CORRECTION>()) out<<' '<<value;
        out<<'\n';
      });
    }
    lattice.setProcessingContext(ProcessingContext::Simulation);
  };
  dump(0);
  for(int step=1;step<=steps;++step) {
    if(step==2) {
      // Changing both parameters detects stale copies in the preparation stage.
      lattice.template setParameter<descriptors::OMEGA>(T(1.73));
      lattice.template setParameter<collision::CUM_BULK_OMEGA>(T(0.93));
    }
    lattice.collideAndStream();
    dump(step);
  }
}

int main(int argc,char** argv) {
  if(argc==2 && std::string(argv[1])=="stencil") {
    T h,q[5];int domain[5];
    std::cout<<std::scientific<<std::setprecision(17);
    while(std::cin>>h) {
      for(int& v:domain) std::cin>>v;
      for(T& v:q) std::cin>>v;
      auto result=olb::cumulant::differentiate<T>([&](int i) {return olb::cumulant::Sample<T>{q[i+2],domain[i+2]};},h);
      std::cout<<result.value<<' '<<int(result.stencil)<<'\n';
    }
    return 0;
  }
  if(argc!=7) return 2;
  olb::initialize(&argc,&argv,false,false);
  const std::string model=argv[1],kind=argv[4],prefix=argv[6];
  const int blocks=std::stoi(argv[2]),steps=std::stoi(argv[3]);
  const bool forced=std::stoi(argv[5]);
  try {
    if(model=="K15") simulate<olb::cumulant::K15>(blocks,steps,kind,forced,prefix);
    else if(model=="K17") simulate<olb::cumulant::K17>(blocks,steps,kind,forced,prefix);
    else if(model=="K17L") simulate<olb::cumulant::K17L>(blocks,steps,kind,forced,prefix);
    else if(model=="KF3") simulate<olb::cumulant::KF3>(blocks,steps,kind,forced,prefix);
    else if(model=="KF3L") simulate<olb::cumulant::KF3L>(blocks,steps,kind,forced,prefix);
    else if(model=="K17GR") simulate<olb::cumulant::K17GR>(blocks,steps,kind,forced,prefix);
    else if(model=="KF3GR") simulate<olb::cumulant::KF3GR>(blocks,steps,kind,forced,prefix);
    else return 2;
  } catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 4;
  }
}
