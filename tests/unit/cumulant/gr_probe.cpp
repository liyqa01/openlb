// SPDX-License-Identifier: GPL-2.0-or-later
#include "olb3D.h"
#include "olb3D.hh"
#include <iomanip>
using T=double;
using D=olb::descriptors::D3Q27<olb::descriptors::tag::CUM,olb::cumulant::ADVECTION_CORRECTION>;
template<class M>void probe(bool rateOnly){
 T w1,w2,cw,rho,u[3],limit[3];std::cin>>w1>>w2>>cw;for(auto& x:limit)std::cin>>x;
 auto valid=olb::cumulant::validateParameters<M,D>(w1,w2,std::array<T,3>{limit[0],limit[1],limit[2]},cw);
 if(rateOnly){T value,rate;std::cin>>value>>rate>>rho;std::cout<<olb::cum<D>::template thirdOrderRate<M>(value,rate,rho,limit[0],cw)<<'\n';return;}
 T force[3],H[3],f[27];for(auto& x:force)std::cin>>x;for(auto& x:H)std::cin>>x;for(auto& x:f)std::cin>>x;
 olb::CellD<T,D> cell;
 for(int q=0;q<27;++q){int index=olb::descriptors::c<D>(q,0)+1+3*(olb::descriptors::c<D>(q,1)+1)+9*(olb::descriptors::c<D>(q,2)+1);cell[q]=f[index]-olb::descriptors::t<T,D>(q);}
 olb::momenta::BulkTuple::type<D>().computeRhoU(cell,rho,u);for(int j=0;j<3;++j)u[j]+=force[j]/2;
 cell.template setField<olb::cumulant::ADVECTION_CORRECTION>({H[0],H[1],H[2]});
 olb::cum<D>::template collide<M>(cell,w1,w2,rho,u,limit,cw);
 for(int q=0;q<27;++q){int index=olb::descriptors::c<D>(q,0)+1+3*(olb::descriptors::c<D>(q,1)+1)+9*(olb::descriptors::c<D>(q,2)+1);f[index]=cell[q]+olb::descriptors::t<T,D>(q);}
 for(T x:f)std::cout<<x<<'\n';
}
int main(int argc,char**argv){std::cout<<std::setprecision(17);try{
 std::string model=argv[1];bool rates=argc>2&&std::string(argv[2])=="rate";
 if(model=="validation"){
   using M=olb::cumulant::K17GR;using DY=olb::CUMWithBulkDynamics<T,D,olb::momenta::BulkTuple,M>;
   using P=olb::StaticParametersD<T,D>::include<DY::parameters>;P p{};
   p.set<olb::descriptors::OMEGA>(1.96);p.set<olb::collision::CUM_BULK_OMEGA>(1.);
   p.set<olb::collision::CUM_GR_COEFFICIENT>(13.);olb::cumulant::ParameterValidator<T,M,true> v;
   v(p);v(p);if(v.evaluationCount()!=1)throw std::runtime_error("validation cache failed");
   p.set<olb::collision::CUM_GR_COEFFICIENT>(14.);v(p);if(v.evaluationCount()!=2)throw std::runtime_error("parameter update not validated");
   int rejected=0;
   for(T x:{-1.,std::numeric_limits<T>::quiet_NaN(),std::numeric_limits<T>::infinity()}){
     p.set<olb::collision::CUM_GR_COEFFICIENT>(x);try{v(p);}catch(const std::invalid_argument&){++rejected;}
   }
   try{olb::cum<D>::thirdOrderRate<M>(std::numeric_limits<T>::quiet_NaN(),.1,1.,0.,13.);}catch(const std::domain_error&){++rejected;}
   if(rejected!=4)throw std::runtime_error("invalid GR states accepted");std::cout<<"4\n";return 0;
 }
#define CHOOSE(M) if(model==#M){probe<olb::cumulant::M>(rates);return 0;}
 CHOOSE(K15) CHOOSE(K17) CHOOSE(K17L) CHOOSE(KF3) CHOOSE(KF3L)
 CHOOSE(K17GR) CHOOSE(KF3GR)
 throw std::invalid_argument("unknown model");
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 3;}}
