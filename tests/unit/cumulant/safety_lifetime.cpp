// SPDX-License-Identifier: GPL-2.0-or-later
// Operator registration must not retain a pointer to a destroyed operator.
#include <olb.h>
#include <iostream>
#include <memory>
#include <type_traits>

int main(int argc,char** argv) {
  olb::initialize(&argc,&argv,false,false);
  using T=double;
  using D=olb::descriptors::D3Q27<olb::descriptors::tag::CUM>;
  using DY=olb::CUMdynamics<T,D>;
  using Block=olb::ConcreteBlockLattice<T,D,olb::Platform::CPU_SISD>;
  using Operator=olb::ConcreteBlockCollisionO<T,D,olb::Platform::CPU_SISD,DY>;
  std::cout<<"block_move_constructible="<<std::is_move_constructible_v<Block>
           <<" operator_move_constructible="<<std::is_move_constructible_v<Operator><<'\n';
  for(int repeat=0;repeat<4;++repeat) {
    Block block(olb::Vector<int,3>{2,2,2},1);
    block.setStatisticsEnabled(false);
    block.setIntrospectability(false);
    block.forCoreSpatialLocations([&](olb::LatticeR<3> p) {
      block.defineDynamics(p,olb::meta::id<DY>{});
      const T u[3]={.02,-.01,.005};
      block.get(p).iniEquilibrium(T(1),u);
    });
    block.setParameter<olb::descriptors::OMEGA>(1.9);
    for(int again=0;again<3;++again) {
      auto independent=std::make_unique<Operator>();
      independent->setup(block);
      auto moved=std::make_unique<Operator>(std::move(*independent));
      independent.reset();
      moved.reset();
      block.validateParameters();
    }
    block.forCoreSpatialLocations([&](olb::LatticeR<3> p) {
      block.defineDynamics(p,olb::meta::id<olb::BGKdynamics<T,D>>{});
    });
    block.setParameter<olb::descriptors::OMEGA>(2.);
    block.validateParameters(); // Inactive CUM parameters must be ignored.
    block.forCoreSpatialLocations([&](olb::LatticeR<3> p) {
      block.defineDynamics(p,olb::meta::id<DY>{});
    });
    block.setParameter<olb::descriptors::OMEGA>(1.9);
    block.validateParameters();
    block.collide();
  }
  std::cout<<"LIFETIME_PASS\n";
}
