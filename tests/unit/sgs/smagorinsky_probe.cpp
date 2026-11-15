// SPDX-License-Identifier: GPL-2.0-or-later
#include "olb3D.h"
#ifdef SGS_CSE
#include "olb3D.hh"
#endif
#include <iomanip>
#include <iostream>
#ifdef SGS_FLOAT
using T=float;
#else
using T=double;
#endif
#ifndef SGS_Q
#define SGS_Q 27
#endif
#if SGS_Q == 19
using D=olb::descriptors::D3Q19<olb::descriptors::FORCE>;
#else
using D=olb::descriptors::D3Q27<olb::descriptors::FORCE>;
#endif
template<bool FORCED> void run(T rho,T wm,T cs,T* u,T* a,T* stress) {
 using Dyn=std::conditional_t<FORCED,olb::SmagorinskyForcedBGKdynamics<T,D>,olb::SmagorinskyBGKdynamics<T,D>>;
 using M=typename Dyn::MomentaF;
 olb::CellD<T,D> cell;
 olb::FieldD<T,D,olb::descriptors::FORCE> force;
 for(int j=0;j<3;++j)force[j]=a[j];cell.setField<olb::descriptors::FORCE>(force);
 for(int q=0;q<D::q;++q){
  T cu=0,ca=0,uu=0,ua=0,second=0;
  for(int i=0;i<3;++i){T c=olb::descriptors::c<D>(q,i);cu+=c*u[i];ca+=c*a[i];uu+=u[i]*u[i];ua+=u[i]*a[i];
   for(int j=0;j<3;++j)second+=(c*olb::descriptors::c<D>(q,j)-(i==j?T(1)/3:0))*stress[3*i+j];}
  T w=olb::descriptors::t<T,D>(q);
  cell[q]=w*(rho*(1+3*cu+T(4.5)*cu*cu-T(1.5)*uu)-1)
          -T(.5)*rho*w*(3*(ca-ua)+9*cu*ca)+T(4.5)*w*second;
 }
 olb::ParametersOfOperatorD<T,D,Dyn> p;p.template set<olb::descriptors::OMEGA>(wm);p.template set<olb::collision::LES::SMAGORINSKY>(cs);
 T measuredRho,vel[3],pi[6];M().computeRhoU(cell,measuredRho,vel);M().computeStress(cell,pi);
 using MF=std::conditional_t<FORCED,olb::momenta::ForcedWithStress<olb::momenta::BulkTuple>,olb::momenta::BulkTuple>;
 using Eval=olb::collision::detail::SmagorinskyEffectiveOmega<olb::collision::BGK,D,MF,olb::equilibria::SecondOrder>;
 T effective=Eval{}.computeEffectiveOmega(cell,p);
 std::cout<<effective<<' '<<measuredRho;
 for(T x:vel)std::cout<<' '<<x;for(T x:pi)std::cout<<' '<<x;
 #ifdef SGS_CSE
 auto optimized=cell;auto optParameters=p;
 olb::dynamics::CSE<Dyn>{}.collide(optimized,optParameters);
#endif
 // Exercise actual forced inner collision too; shared molecular parameter lifetime is tested separately.
 typename Dyn::CollisionO{}.apply(cell,p);
 for(int q=0;q<D::q;++q)std::cout<<' '<<cell[q];
#ifdef SGS_CSE
 for(int q=0;q<D::q;++q)std::cout<<' '<<optimized[q];
#endif
 std::cout<<'\n';
}
int main(){std::cout<<std::setprecision(std::numeric_limits<T>::max_digits10);int f;T rho,wm,cs,u[3],a[3],stress[9];while(std::cin>>f>>rho>>wm>>cs){for(auto&x:u)std::cin>>x;for(auto&x:a)std::cin>>x;for(auto&x:stress)std::cin>>x;if(!std::cin)return 2;if(f)run<true>(rho,wm,cs,u,a,stress);else run<false>(rho,wm,cs,u,a,stress);}}
