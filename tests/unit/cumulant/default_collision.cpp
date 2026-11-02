// SPDX-License-Identifier: GPL-2.0-or-later
// Reproduce the published copy bug and verify the intentional default migration.
#include <olb.h>
#include <iomanip>

int main() {
  using T=double;
  using D=olb::descriptors::D3Q27<olb::descriptors::tag::CUM>;
  using DY=olb::CUMdynamics<T,D>;
  using Explicit=olb::CUMdynamics<T,D,olb::momenta::BulkTuple,olb::cumulant::K15>;
  static_assert(std::is_same_v<DY,Explicit>);
  using Old=olb::LegacyCUMdynamics<T,D>;
  using P=olb::StaticParametersD<T,D>::include<DY::parameters>;
  P parameters;parameters.set<olb::descriptors::OMEGA>(1.9);
  std::cout<<std::setprecision(17)<<"mode,before,historical,default,expected\n";
  for (int order : {2,3}) {
    olb::CellD<T,D> input,legacy,current,explicitModel;
    for (int q=0;q<27;++q) {
      const int x=olb::descriptors::c<D>(q,0),y=olb::descriptors::c<D>(q,1),z=olb::descriptors::c<D>(q,2);
      input[q]=.1*olb::descriptors::t<T,D>(q)*x*y*(order==3 ? z : 1);
      legacy[q]=current[q]=explicitModel[q]=input[q];
    }
    Old().collide(legacy,parameters);DY().collide(current,parameters);Explicit().collide(explicitModel,parameters);
    auto moment=[&](auto& cell) {
      T value=0;
      for(int q=0;q<27;++q) {
        const int x=olb::descriptors::c<D>(q,0),y=olb::descriptors::c<D>(q,1),z=olb::descriptors::c<D>(q,2);
        value+=(cell[q]+olb::descriptors::t<T,D>(q))*x*y*(order==3 ? z : 1);
      }
      return value;
    };
    const T before=moment(input),historical=moment(legacy),after=moment(current);
    const T target=order==3 ? 0 : (1-1.9)*before;
    if (std::fabs(historical-before)>2e-15 || std::fabs(after-target)>2e-15)return 2;
    for(int q=0;q<27;++q)if(current[q]!=explicitModel[q])return 3;
    std::cout<<order<<','<<before<<','<<historical<<','<<after<<','<<target<<'\n';
  }
}
