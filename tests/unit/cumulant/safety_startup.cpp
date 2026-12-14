// SPDX-License-Identifier: GPL-2.0-or-later
// First PreCollide and population-checkpoint restart must ignore stale q/H.
#include <olb.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string>
#include <vector>

using T=double;
using D=olb::descriptors::D3Q27<olb::descriptors::tag::CUM,
  olb::cumulant::ADVECTION_FLUX,olb::cumulant::ADVECTION_CORRECTION,olb::cumulant::FD_DOMAIN>;
using DY=olb::CUMWithBulkDynamics<T,D,olb::momenta::BulkTuple,olb::cumulant::KF3GR>;

std::vector<T> run(const std::string& kind,const std::string& prefix,
                   bool poisoned,bool resumed) {
  using namespace olb;
  const bool periodic=kind=="periodic";
  const int ny=kind=="thin1"?3:kind=="thin2"?4:8;
  CuboidDecomposition<T,3> cuboids({0,0,0},1.,{12,ny,6},4);
  cuboids.setPeriodicity({periodic,periodic,periodic});
  HeuristicLoadBalancer<T> load(cuboids);
  SuperGeometry<T,3> geometry(cuboids,load,2);
  for(int b=0;b<load.size();++b) {
    auto& geo=geometry.getBlockGeometry(b);
    geo.forCoreSpatialLocations([&](LatticeR<3> p) {
      auto x=geo.getPhysR(p);
      bool wall=!periodic && (x[0]<.5||x[0]>10.5||x[1]<.5||x[1]>ny-1.5||x[2]<.5||x[2]>4.5);
      geo.set(p,wall?2:1);
    });
  }
  geometry.communicate();
  SuperLattice<T,D> lattice(cuboids,load,2);
  lattice.setUnitConverter(1.,1.,12.,.03,.01,1.);lattice.setStatisticsOff();
  lattice.defineDynamics<BounceBack>(geometry,2);lattice.defineDynamics<DY>(geometry,1);
  lattice.setParameter<descriptors::OMEGA>(1.9);
  lattice.setParameter<collision::CUM_BULK_OMEGA>(1.05);
  lattice.setParameter<collision::CUM_GR_COEFFICIENT>(13.);
  for(int b=0;b<load.size();++b) {
    auto& block=lattice.getBlock<ConcreteBlockLattice<T,D,Platform::CPU_SISD>>(b);
    for(int d=0;d<3;++d) {
      std::fill_n(block.getField<cumulant::ADVECTION_FLUX>()[d].data(),block.getNcells(),poisoned?std::numeric_limits<T>::quiet_NaN():0.);
      std::fill_n(block.getField<cumulant::ADVECTION_CORRECTION>()[d].data(),block.getNcells(),poisoned?12345.:0.);
    }
    block.forCoreSpatialLocations([&](LatticeR<3> p) {
      auto cell=block.get(p);auto x=geometry.getBlockGeometry(b).getPhysR(p);
      const T u[3]={.02+.003*std::sin(x[0]),-.01+.002*std::cos(x[1]),.001*std::sin(x[2])};
      cell.iniEquilibrium(1.,u);
      for(int q=0;q<27;++q) {
        const int cx=descriptors::c<D>(q,0),cy=descriptors::c<D>(q,1);
        cell[q]+=.001*descriptors::t<T,D>(q)*(cx*cx-cy*cy);
      }
    });
  }
  cumulant::installAdvectionCorrection<DY>(lattice,geometry,{1},{2});
  for(int b=0;b<load.size();++b)lattice.getBlock(b).forCoreSpatialLocations([&](LatticeR<3> p) {
    const auto h=lattice.getBlock(b).get(p).getField<cumulant::ADVECTION_CORRECTION>();
    for(int d=0;d<3;++d)if(h[d]!=(poisoned?12345.:0.))throw std::runtime_error("SETUP_TOUCHED_H before generating q");
  });
  lattice.initialize();
  auto populations=[&]() {
    std::vector<T> f;
    for(int b=0;b<load.size();++b)lattice.getBlock(b).forCoreSpatialLocations([&](LatticeR<3> p) {
      auto cell=lattice.getBlock(b).get(p);for(int q=0;q<27;++q)f.push_back(cell[q]);
    });
    return f;
  };
  const std::string checkpoint=prefix+".checkpoint.rank"+std::to_string(singleton::mpi().getRank());
  if(resumed) {
    // Same populations-only checkpoint contract as the research frontend:
    // step=1, static geometry, same ranks/blocks and parameters. Derived q/H
    // are deliberately poisoned rather than treated as authoritative state.
    std::ifstream in(checkpoint,std::ios::binary);std::uint64_t step,count;
    in.read(reinterpret_cast<char*>(&step),sizeof(step));in.read(reinterpret_cast<char*>(&count),sizeof(count));
    if(!in||step!=1||count!=populations().size())throw std::runtime_error("checkpoint metadata mismatch");
    for(int b=0;b<load.size();++b)lattice.getBlock(b).forCoreSpatialLocations([&](LatticeR<3> p) {
      auto cell=lattice.getBlock(b).get(p);for(int q=0;q<27;++q)in.read(reinterpret_cast<char*>(&cell[q]),sizeof(T));
    });
    if(!in)throw std::runtime_error("checkpoint incomplete");
  }
  std::vector<T> first;
  for(int step=resumed?2:1;step<=2;++step) {
    lattice.collideAndStream();
    if(step==1) {
      first=populations();
      if(!poisoned) {
        std::ofstream out(checkpoint,std::ios::binary);std::uint64_t number=1,count=first.size();
        out.write(reinterpret_cast<char*>(&number),sizeof(number));out.write(reinterpret_cast<char*>(&count),sizeof(count));
        out.write(reinterpret_cast<const char*>(first.data()),first.size()*sizeof(T));
      }
    }
    const std::string tag=resumed?"resume":poisoned?"poison":"baseline";
    std::ofstream out(prefix+"."+tag+".step"+std::to_string(step)+".rank"+std::to_string(singleton::mpi().getRank())+".csv");
    out<<std::setprecision(17);
    for(int b=0;b<load.size();++b)lattice.getBlock(b).forCoreSpatialLocations([&](LatticeR<3> p) {
      auto cell=lattice.getBlock(b).get(p);auto x=geometry.getBlockGeometry(b).getPhysR(p);
      const bool fluid=geometry.getBlockGeometry(b).getMaterial(p)==1;
      out<<x[0]<<','<<x[1]<<','<<x[2];
      for(int q=0;q<27;++q) {if(!std::isfinite(cell[q]))throw std::runtime_error("non-finite population");out<<','<<cell[q];}
      for(auto field:{cell.getField<cumulant::ADVECTION_FLUX>(),cell.getField<cumulant::ADVECTION_CORRECTION>()}) {
        for(int d=0;d<3;++d) {
          const T value=fluid?field[d]:0.;if(!std::isfinite(value))throw std::runtime_error("non-finite fluid q/H");out<<','<<value;
        }
      }
      out<<'\n';
    });
  }
  auto result=populations();result.insert(result.end(),first.begin(),first.end());return result;
}

int main(int argc,char** argv) {
  olb::initialize(&argc,&argv,false,false);
  try {
    if(argc!=3)return 3;
    auto baseline=run(argv[1],argv[2],false,false);
    auto poisoned=run(argv[1],argv[2],true,false);
    auto resumed=run(argv[1],argv[2],true,true);
    if(baseline!=poisoned || !std::equal(resumed.begin(),resumed.end(),baseline.begin()))throw std::runtime_error("startup/restart population mismatch");
    std::cout<<"STARTUP_RESTART_PASS rank="<<olb::singleton::mpi().getRank()<<'\n';
  } catch(const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    olb::singleton::exit(3);
  }
}
