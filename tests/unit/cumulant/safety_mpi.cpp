// SPDX-License-Identifier: GPL-2.0-or-later
// Rank-local failures must exit through OpenLB's MPI_Abort path, not hang peers.
#include <olb.h>
#include <iostream>
#include <limits>
#include <string>

using T=double;
#ifdef CUM_SAFETY_KF3
using D=olb::descriptors::D3Q27<olb::descriptors::tag::CUM,
  olb::cumulant::ADVECTION_FLUX,olb::cumulant::ADVECTION_CORRECTION,olb::cumulant::FD_DOMAIN>;
#else
using D=olb::descriptors::D3Q27<olb::descriptors::tag::CUM>;
#endif

template<class MODEL>
void test(const std::string& mode) {
  using namespace olb;
  using DY=CUMWithBulkDynamics<T,D,momenta::BulkTuple,MODEL>;
  CuboidDecomposition<T,3> cuboids({0,0,0},1.,{12,8,6},4);
  cuboids.setPeriodicity({true,true,true});
  HeuristicLoadBalancer<T> load(cuboids);
  SuperGeometry<T,3> geometry(cuboids,load,2);
  for(int b=0;b<load.size();++b) {
    auto& geo=geometry.getBlockGeometry(b);
    geo.forCoreSpatialLocations([&](LatticeR<3> p){geo.set(p,1);});
  }
  geometry.communicate();
  SuperLattice<T,D> lattice(cuboids,load,2);
  lattice.setUnitConverter(1.,1.,12.,.03,.01,1.);
  lattice.setStatisticsOff();
  lattice.template defineDynamics<DY>(geometry,1);
  lattice.template setParameter<descriptors::OMEGA>(1.9);
  lattice.template setParameter<collision::CUM_BULK_OMEGA>(1.05);
  if constexpr(MODEL::limited)lattice.template setParameter<collision::CUM_LIMITER>({.01,.02,.03});
  if constexpr(cumulant::usesGR<MODEL>)lattice.template setParameter<collision::CUM_GR_COEFFICIENT>(13.);
  for(int b=0;b<load.size();++b)lattice.getBlock(b).forCoreSpatialLocations([&](LatticeR<3> p){
    const T u[3]={.02,-.01,.005};lattice.getBlock(b).get(p).iniEquilibrium(1.,u);
  });
  const bool bad=singleton::mpi().getRank()==singleton::mpi().getSize()-1;
  auto replaceWithBGK=[&]() {
    // SuperGeometry material indicators update global statistics collectively.
    // A rank-local injection must only modify its local Block assignments.
    for(int b=0;b<load.size();++b)lattice.getBlock(b).forCoreSpatialLocations([&](LatticeR<3> p) {
      lattice.getBlock(b).defineDynamics(p,meta::id<BGKdynamics<T,D>>{});
    });
  };
  if(bad && (mode=="setter_gr_empty" || mode=="setter_lambda_empty")) {
    replaceWithBGK();
    if(mode=="setter_gr_empty")lattice.template setParameter<collision::CUM_GR_COEFFICIENT>(-1.);
    else lattice.template setParameter<collision::CUM_LIMITER>({0.,.01,.01});
  }
  if(mode=="inactive_bgk_invalid") {
    replaceWithBGK();
    lattice.template setParameter<descriptors::OMEGA>(std::numeric_limits<T>::quiet_NaN());
  }
  if(mode=="setter_gr" && bad)lattice.template setParameter<collision::CUM_GR_COEFFICIENT>(-1.);
  if(mode=="setter_lambda" && bad)lattice.template setParameter<collision::CUM_LIMITER>({.01,0.,.03});
  if(mode=="setter_omega" && bad)lattice.template setParameter<descriptors::OMEGA>(std::numeric_limits<T>::quiet_NaN());
#ifdef CUM_SAFETY_KF3
  if constexpr(MODEL::advectionCorrection) {
    if(mode=="setup_dynamics" && bad)lattice.getBlock(0).defineDynamics({0,0,0},meta::id<BGKdynamics<T,D>>{});
    cumulant::installAdvectionCorrection<DY>(lattice,geometry,
      mode=="setup_empty" && bad ? std::vector<int>{} : std::vector<int>{1});
    if(mode=="setup_duplicate")cumulant::installAdvectionCorrection<DY>(lattice,geometry);
  }
#endif
  lattice.initialize();
  if(bad) {
    auto& block=lattice.getBlock(0);
    auto& params=DY().getParameters(block);
    if(mode=="raw_omega")params.template set<descriptors::OMEGA>(std::numeric_limits<T>::infinity());
    if constexpr(cumulant::usesGR<MODEL>) {
      if(mode=="raw_gr")params.template set<collision::CUM_GR_COEFFICIENT>(std::numeric_limits<T>::quiet_NaN());
      if(mode=="effective_rate") {
        params.template set<collision::CUM_GR_COEFFICIENT>(1e8);
        auto cell=block.get({0,0,0});
        for(int q=0;q<27;++q)cell[q]+=.01*descriptors::t<T,D>(q)
          *descriptors::c<D>(q,0)*descriptors::c<D>(q,1)*descriptors::c<D>(q,2);
      }
    }
    if constexpr(MODEL::limited) {
      if(mode=="raw_lambda")params.template set<collision::CUM_LIMITER>({.01,-1.,.03});
    }
    if(mode=="nonfinite_population")block.get({0,0,0})[0]=std::numeric_limits<T>::quiet_NaN();
#ifdef CUM_SAFETY_KF3
    if constexpr(MODEL::advectionCorrection) {
      if(mode=="prepare_topology") {
        const olb::LatticeR<3> center{1,1,1};
        for(int k : {-2,-1,1,2}) {
          auto p=center;p[0]+=k;block.get(p).template setField<cumulant::FD_DOMAIN>(0.);
        }
      }
    }
#endif
  }
  lattice.collideAndStream();
  if(mode!="normal")throw std::runtime_error("injected abnormal condition was not detected");
  std::cout<<"NORMAL_PASS rank="<<singleton::mpi().getRank()<<'\n';
}

int main(int argc,char** argv) {
  olb::initialize(&argc,&argv,false,false);
  try {
    if(argc!=3)return 3;
    const std::string mode=argv[1],model=argv[2];
    if(model=="K17GR")test<olb::cumulant::K17GR>(mode);
    else if(model=="K17L")test<olb::cumulant::K17L>(mode);
#ifdef CUM_SAFETY_KF3
    else if(model=="KF3GR")test<olb::cumulant::KF3GR>(mode);
    else if(model=="KF3L")test<olb::cumulant::KF3L>(mode);
#endif
    else return 3;
    return 0;
  } catch(const std::exception& error) {
    // Deliberately do not repair the library's failure policy in this fixture.
    // Old rank-local exceptions can leave peers in halo communication/finalize.
    std::cerr<<"APPLICATION_CAUGHT rank="<<olb::singleton::mpi().getRank()<<": "<<error.what()<<std::endl;
    return 5;
  }
}
