// SPDX-License-Identifier: GPL-2.0-or-later
// Short isolated arithmetic timings; q/H timings are not additive solver costs.
#include <olb.h>
#include <chrono>
#include <iomanip>
#include <vector>
#include <atomic>

using T=double;
using D=olb::descriptors::D3Q27<olb::descriptors::tag::CUM,
  olb::cumulant::ADVECTION_CORRECTION>;
using Kernel=olb::cum<D>;
struct State {olb::CellD<T,D> cell;T flux[3]{},h[3]{};};

template <typename MODEL>
void measure(int repeats) {
  const int n=16,count=n*n*n;
  std::vector<State> cells(count);
  const T limit[3]={.01,.01,.01},w1=1.96,w2=1,gr=13;
  for(int i=0;i<count;++i) {
    auto& a=cells[i];T rho=1+.0001*std::sin(i+.3),u[3]={.02*std::sin(i+.7),-.01*std::cos(i+.2),.003};T eq[27];
    olb::equilibria::CumulantProduct::type<D,olb::momenta::BulkTuple>().compute(a.cell,rho,u,eq);
    for(int q=0;q<27;++q)a.cell[q]=eq[q]+1e-6*std::sin((i+1.)*(q+1));
    a.cell.template setField<olb::cumulant::ADVECTION_CORRECTION>({1e-9,-2e-9,3e-9});
  }
  auto timed=[&](const char* label,auto operation) {
    for(int j=0;j<4;++j)operation();
    auto begin=std::chrono::steady_clock::now();
    for(int j=0;j<repeats;++j){std::atomic_signal_fence(std::memory_order_seq_cst);operation();}
    const T elapsed=std::chrono::duration<T>(std::chrono::steady_clock::now()-begin).count();
    T checksum=0;for(auto& a:cells)checksum+=a.cell[0]+a.flux[0]+a.h[0];
    std::cout<<MODEL::name<<','<<label<<','<<elapsed*1e9/(count*repeats)<<','<<checksum<<'\n';
  };
  timed("collision",[&] {
    for(auto& a:cells){T rho,u[3];olb::momenta::BulkTuple::type<D>().computeRhoU(a.cell,rho,u);
      Kernel::collide<MODEL>(a.cell,w1,w2,rho,u,limit,gr);}
  });
  if constexpr(MODEL::advectionCorrection) {
    timed("q_local",[&] {
      for(auto& a:cells){T rho,u[3];olb::momenta::BulkTuple::type<D>().computeRhoU(a.cell,rho,u);
        Kernel::computeAdvectionFlux(a.cell,rho,u,w1,w2,a.flux);}
    });
    timed("H_centered",[&] {
      for(int z=0;z<n;++z)for(int y=0;y<n;++y)for(int x=0;x<n;++x){
        auto id=[&](int a,int b,int c){return (a+n)%n+n*((b+n)%n+n*((c+n)%n));};
        const int i=id(x,y,z);
        cells[i].h[0]=(cells[id(x+1,y,z)].flux[0]-cells[id(x-1,y,z)].flux[0])/2;
        cells[i].h[1]=(cells[id(x,y+1,z)].flux[1]-cells[id(x,y-1,z)].flux[1])/2;
        cells[i].h[2]=(cells[id(x,y,z+1)].flux[2]-cells[id(x,y,z-1)].flux[2])/2;
      }
    });
  }
}
int main(int argc,char** argv) {
  const int repeats=argc>1?std::stoi(argv[1]):32;
  if(repeats<1 || repeats>1000)return 2;
  std::cout<<std::setprecision(17)<<"model,stage,ns_per_cell,checksum\n";
  measure<olb::cumulant::K17>(repeats);measure<olb::cumulant::K17GR>(repeats);
  measure<olb::cumulant::KF3>(repeats);measure<olb::cumulant::KF3GR>(repeats);
}
