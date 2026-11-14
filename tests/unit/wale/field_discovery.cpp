// SPDX-License-Identifier: GPL-2.0-or-later
// Dynamic-field discovery uses a zero-parameter synthetic collision.
#include "olb3D.h"
#include "olb3D.hh"
#include <iostream>

template<typename D>
bool witness() {
  using namespace olb;
  using DY=WALEBGKdynamics<double,D>;
  static_assert(!D::template provides<descriptors::VELO_GRAD>());
  const auto accessed=introspection::getFieldsAccessedByDynamics<double,D,DY>();
  bool discovered=false;
  for(const auto& field:accessed)
    discovered |= field.name()==fields::name<Array<descriptors::VELO_GRAD>>();
  ConcreteBlockLattice<double,D,Platform::CPU_SISD> block(Vector<int,3>{2,2,2},1);
  block.setDynamics(block.getCellId({0,0,0}),meta::id<DY>{});
  const bool allocated=block.template hasData<Array<descriptors::VELO_GRAD>>();
  std::cout<<"INTROSPECTION_RESULT {\"q\":"<<D::q
    <<",\"descriptor_declares_gradient\":false,\"discovered\":"<<(discovered ? "true" : "false")
    <<",\"automatically_allocated\":"<<(allocated ? "true" : "false")<<"}\n";
  return discovered && allocated;
}
int main(int argc,char** argv) {
  olb::initialize(&argc,&argv,false,false);
  const bool a=witness<olb::descriptors::D3Q19<>>();
  const bool b=witness<olb::descriptors::D3Q27<>>();
  return a && b ? 0 : 1;
}
