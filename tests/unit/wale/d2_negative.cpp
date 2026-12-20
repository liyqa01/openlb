// SPDX-License-Identifier: GPL-2.0-or-later
#include "olb3D.h"
using D=olb::descriptors::D2Q9<olb::descriptors::VELO_GRAD>;
using DY=olb::WALEBGKdynamics<double,D>;
int main() {
  olb::CellD<double,D> c;
  c.setField<olb::descriptors::VELO_GRAD>(olb::FieldD<double,D,olb::descriptors::VELO_GRAD>(0.));
  olb::ParametersOfOperatorD<double,D,DY> p;
  p.set<olb::descriptors::OMEGA>(1.6);p.set<olb::collision::LES::SMAGORINSKY>(.5);
  return DY::CollisionO().computeEffectiveOmega(c,p)==1.6 ? 0 : 1;
}
