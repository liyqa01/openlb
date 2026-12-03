// SPDX-License-Identifier: GPL-2.0-or-later
#include "dynamics/sgsNrcsm.h"
#include <iomanip>
#include <iostream>
#ifdef NRCSM_FLOAT
using T=float;
#else
using T=double;
#endif
int main() {
  std::cout<<std::setprecision(18);
  double coefficient,input[9];
  while (std::cin>>coefficient) {
    T g[9];for (int i=0;i<9;++i) {if (!(std::cin>>input[i])) return 2;g[i]=T(input[i]);}
    const auto value=olb::sgs::evaluateNrcsm(g,T(coefficient));
    std::cout<<value.viscosity<<' '<<value.coefficient<<' '<<value.structure<<'\n';
  }
}
