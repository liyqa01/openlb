// SPDX-License-Identifier: GPL-2.0-or-later
// The normal auto-CSE choice before/after the force-specific correction.
#include "olb3D.h"
#include "olb3D.hh"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>
using T=double;using D=olb::descriptors::D3Q27<olb::descriptors::FORCE>;
using DY=olb::SmagorinskyForcedBGKdynamics<T,D>;
int main(){constexpr int count=4096,repeats=32;std::vector<olb::CellD<T,D>> cells(count);
 for(int i=0;i<count;++i){T u[3]={.03,.01*std::sin(i+.3),-.02},uu=u[0]*u[0]+u[1]*u[1]+u[2]*u[2];auto&c=cells[i];for(int q=0;q<27;++q){T cu=0;for(int j=0;j<3;++j)cu+=olb::descriptors::c<D>(q,j)*u[j];c[q]=olb::descriptors::t<T,D>(q)*(3*cu+4.5*cu*cu-1.5*uu)+1e-5*std::sin((i+1.)*(q+1));}c.setField<olb::descriptors::FORCE>({1e-6,-2e-6,3e-6});}
 olb::ParametersOfOperatorD<T,D,DY> p;p.set<olb::descriptors::OMEGA>(1.6);p.set<olb::collision::LES::SMAGORINSKY>(.16);
 auto sweep=[&]{for(auto&c:cells)olb::dynamics::CSE<DY>{}.collide(c,p);};for(int j=0;j<4;++j)sweep();auto start=std::chrono::steady_clock::now();for(int j=0;j<repeats;++j)sweep();T seconds=std::chrono::duration<T>(std::chrono::steady_clock::now()-start).count(),checksum=0;for(auto&c:cells)checksum+=c[0];std::cout<<std::setprecision(17)<<seconds<<' '<<seconds*1e9/(count*repeats)<<' '<<checksum<<' '<<olb::dynamics::is_cse_optimized_v<DY><<'\n';}
