// SPDX-License-Identifier: GPL-2.0-or-later
#include "olb3D.h"
#include "olb3D.hh"
#include "dynamics/nrcsmPostProcessor3D.h"
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>

using T=double;
template<int Q> using Descriptor=std::conditional_t<Q==19,
  olb::descriptors::D3Q19<olb::descriptors::FORCE,olb::descriptors::VELO_GRAD,
    olb::sgs::GradientVelocity,olb::sgs::GradientDomain,olb::sgs::NrcsmViscosity,
    olb::sgs::NrcsmOmega,olb::sgs::NrcsmReady>,
  olb::descriptors::D3Q27<olb::descriptors::FORCE,olb::descriptors::VELO_GRAD,
    olb::sgs::GradientVelocity,olb::sgs::GradientDomain,olb::sgs::NrcsmViscosity,
    olb::sgs::NrcsmOmega,olb::sgs::NrcsmReady>>;

template<int Q,bool FORCED,bool ENABLED>
int run(int n,int steps,bool wall,T coefficient,const std::string& mode,const std::string& dump) {
  using namespace olb;using D=Descriptor<Q>;
  using NR=std::conditional_t<FORCED,ForcedNRCSMBGKdynamics<T,D>,NRCSMBGKdynamics<T,D>>;
  using BASE=std::conditional_t<FORCED,ForcedBGKdynamics<T,D>,BGKdynamics<T,D>>;
  using DY=std::conditional_t<ENABLED,NR,BASE>;
  const int ny=mode=="thin"?1:n;
  CuboidDecomposition<T,3> cuboids({0,0,0},1.,{n,wall?ny+2:ny,n},4);
  cuboids.setPeriodicity({true,!wall,true});HeuristicLoadBalancer<T> load(cuboids);
  SuperGeometry<T,3> geometry(cuboids,load,2);
  for(int b=0;b<load.size();++b) {auto& g=geometry.getBlockGeometry(b);
    g.forCoreSpatialLocations([&](LatticeR<3> p) {auto r=g.getPhysR(p);
      g.set(p,wall&&(r[1]==0||r[1]==ny+1)?2:1);});}
  geometry.communicate();SuperLattice<T,D> lattice(cuboids,load,2);
  lattice.setUnitConverter(1.,1.,T(n),.02,(1/1.7-.5)/3,1.);lattice.setStatisticsOff();
  lattice.template defineDynamics<DY>(geometry,1);
  if(wall) lattice.template defineDynamics<BounceBack>(geometry,2);
  lattice.template setParameter<descriptors::OMEGA>(1.7);
  if constexpr(ENABLED) {
    lattice.template setParameter<collision::LES::NRCSM_C>(coefficient);
    if(mode!="missing")sgs::installNrcsm<DY>(lattice,geometry,{1},wall?std::vector<int>{2}:std::vector<int>{});
  }
  const T pi=std::acos(T(-1)),acceleration=FORCED?2e-6:0.;
  auto each=[&](auto f) {for(int b=0;b<load.size();++b) {auto& block=lattice.getBlock(b);
    block.forCoreSpatialLocations([&](LatticeR<3> p) {
      if(geometry.getBlockGeometry(b).getMaterial(p)!=1)return;
      auto c=block.get(p);f(c,geometry.getBlockGeometry(b).getPhysR(p),b,p);
    });}};
  auto velocity=[&](auto r) {
    std::array<T,3> u{.01,.004,-.003};
    if(mode!="uniform") {
      T x=2*pi*r[0]/n,y=wall?pi*(r[1]-.5)/ny:2*pi*r[1]/ny,z=2*pi*r[2]/n;
      u={.012*std::sin(x)*std::cos(y),.008*std::sin(y)*std::cos(z),.01*std::sin(z)*std::cos(x)};
      if(wall)for(T& v:u)v*=std::sin(y);
    }return u;
  };
  each([&](auto& c,auto r,int,auto) {auto u=velocity(r);
    c.template setField<descriptors::FORCE>({acceleration,0.,0.});c.iniEquilibrium(1.,u.data());});
  lattice.initialize();T gradientError=0,nuError=0,rateError=0;
  if constexpr(ENABLED) {
   if(mode!="missing") {
    // Manufacture two distinct current states, including parameter changes.
    for(int update=0;update<2;++update) {
      const T factor=update==0?1.:.7;
      each([&](auto& c,auto r,int,auto) {auto u=velocity(r);for(T& v:u)v*=factor;
        c.iniEquilibrium(1.,u.data());
        c.template setField<descriptors::VELO_GRAD>(std::numeric_limits<T>::quiet_NaN());});
      sgs::prepareNrcsm<DY>(lattice);
      each([&](auto& c,auto r,int,auto) {
        T g[9];auto actual=c.template getField<descriptors::VELO_GRAD>();
        for(int j=0;j<3;++j)for(int d=0;d<3;++d) {
          auto left=r,right=r;left[d]-=1;right[d]+=1;
          for(int k=0;k<3;++k)if(k!=1||!wall){left[k]=std::fmod(left[k]+(k==1?ny:n),T(k==1?ny:n));right[k]=std::fmod(right[k]+(k==1?ny:n),T(k==1?ny:n));}
          if(wall&&d==1&&ny==1)g[3*j+d]=0;
          else if(wall&&d==1&&r[1]==1)g[3*j+d]=factor*(velocity(r)[j]+velocity(right)[j]/3);
          else if(wall&&d==1&&r[1]==ny)g[3*j+d]=-factor*(velocity(r)[j]+velocity(left)[j]/3);
          else g[3*j+d]=factor*(velocity(right)[j]-velocity(left)[j])/2;
          gradientError=std::max(gradientError,std::abs(g[3*j+d]-actual[3*j+d]));
        }
        // Independent long-double raw matrix contractions, not the helper.
        long double A=0,E=0,trace=0;
        for(int i=0;i<3;++i)for(int j=0;j<3;++j){long double x=g[3*i+j],y=g[3*j+i];A+=(x+y)*(x+y)/4;E+=x*x/2;trace+=x*y;}
        const long double F=E?(-trace/2)/E:0;
        const T expected=T(coefficient*std::pow(std::abs(F),1.5L)*std::sqrt(2*A));
        const T we=expected==0?1.7:1.7/(1+3*1.7*expected);
        nuError=std::max(nuError,std::abs(expected-T(c.template getField<sgs::NrcsmViscosity>())));
        rateError=std::max(rateError,std::abs(we-T(c.template getField<sgs::NrcsmOmega>())));
      });
    }
    // Actual automatic first-step lifecycle must replace these poisoned fields.
    each([&](auto&c,auto r,int,auto){auto u=velocity(r);c.iniEquilibrium(1.,u.data());
      c.template setField<descriptors::VELO_GRAD>(std::numeric_limits<T>::quiet_NaN());
      c.template setField<sgs::NrcsmReady>(T(0));});
    if(mode=="bad_coefficient")lattice.template setParameter<collision::LES::NRCSM_C>(std::numeric_limits<T>::infinity());
    if(mode=="duplicate")sgs::installNrcsm<DY>(lattice,geometry,{1},{});
    if(mode=="bad_velocity"&&singleton::mpi().getRank()==0) {
      bool once=false;each([&](auto& c,auto,int,auto){if(!once){c[0]=std::numeric_limits<T>::quiet_NaN();once=true;}});
    }
    if(mode=="bad_mask"&&singleton::mpi().getRank()==0) {
      bool once=false;each([&](auto& c,auto,int,auto){if(!once){c.template setField<sgs::GradientDomain>(T(7));once=true;}});
    }
    if(mode=="bad_rate")lattice.template addCustomTask<stage::PreCollide>([&] {
      if(singleton::mpi().getRank()==0){bool once=false;each([&](auto& c,auto,int,auto){if(!once){c.template setField<sgs::NrcsmOmega>(T(3));once=true;}});}
    });
   }
  }
  auto inventory=[&] {
    std::array<T,4> m{};
    for(int b=0;b<load.size();++b)lattice.getBlock(b).forCoreSpatialLocations([&](LatticeR<3> p){
      auto c=lattice.getBlock(b).get(p);auto r=geometry.getBlockGeometry(b).getPhysR(p);
      if(geometry.getBlockGeometry(b).getMaterial(p)==1){T rho,u[3];typename DY::MomentaF().computeRhoU(c,rho,u);m[0]+=rho;for(int j=0;j<3;++j)m[j+1]+=rho*u[j];}
      else for(int q=0;q<Q;++q)if((r[1]==0&&descriptors::c<D>(q,1)==-1)||(r[1]==ny+1&&descriptors::c<D>(q,1)==1))m[0]+=c[q]+descriptors::t<T,D>(q);
    });
#ifdef PARALLEL_MODE_MPI
    for(T& x:m)singleton::mpi().reduceAndBcast(x,MPI_SUM);
#endif
    return m;
  };
  const auto initial=inventory();T seconds=0;
  for(int step=0;step<steps;++step) {
    if(step==3)lattice.template setParameter<descriptors::OMEGA>(1.8);
    auto before=std::chrono::steady_clock::now();lattice.collideAndStream();
    if(step>=2)seconds+=std::chrono::duration<T>(std::chrono::steady_clock::now()-before).count();
  }
  const auto final=inventory();T rhoMin=1e300,rhoMax=0,mach=0,nuMax=0,nuMin=1e300,omegaMin=2,omegaMax=0,molecularError=0;
  std::vector<T> populations(dump.empty()?0:std::size_t(n)*ny*n*Q);
  each([&](auto&c,auto r,int b,auto){T rho,u[3];typename DY::MomentaF().computeRhoU(c,rho,u);
    if(!std::isfinite(rho)||rho<=0)sgs::nrcsmError("invalid runtime density");
    rhoMin=std::min(rhoMin,rho);rhoMax=std::max(rhoMax,rho);mach=std::max(mach,std::sqrt(3*util::normSqr<T,3>(u)));
    T nu=0,w=1.8;if constexpr(ENABLED){nu=c.template getField<sgs::NrcsmViscosity>();w=c.template getField<sgs::NrcsmOmega>();}
    nuMin=std::min(nuMin,nu);nuMax=std::max(nuMax,nu);omegaMin=std::min(omegaMin,w);omegaMax=std::max(omegaMax,w);
    if constexpr(ENABLED)molecularError=std::max(molecularError,std::abs(DY().getParameters(lattice.getBlock(b)).template get<descriptors::OMEGA>()-1.8));
    const int id=(int(std::round(r[0]))*ny+int(std::round(r[1]))-(wall?1:0))*n+int(std::round(r[2]));
    for(int q=0;q<Q;++q){if(!std::isfinite(c[q]))sgs::nrcsmError("nonfinite distribution");if(!dump.empty())populations[id*Q+q]=c[q];}
  });
#ifdef PARALLEL_MODE_MPI
  for(T* x:{&gradientError,&nuError,&rateError,&rhoMax,&mach,&nuMax,&omegaMax,&molecularError,&seconds})singleton::mpi().reduceAndBcast(*x,MPI_MAX);
  for(T* x:{&rhoMin,&nuMin,&omegaMin})singleton::mpi().reduceAndBcast(*x,MPI_MIN);
  if(!dump.empty()){std::vector<T> combined(populations.size());singleton::mpi().allreduce(populations.data(),combined.data(),int(populations.size()),MPI_SUM);populations.swap(combined);}
#endif
  const T mass=std::abs(final[0]-initial[0])/initial[0];T momentum=0;
  if(!wall)for(int j=0;j<3;++j)momentum=std::max(momentum,std::abs(final[j+1]-initial[j+1]-steps*initial[0]*(j==0?acceleration:0))/initial[0]);
  const bool pass=mass<2e-12&&momentum<2e-12&&gradientError<3e-16&&nuError<3e-16&&rateError<2e-14&&molecularError==0&&nuMin>=0&&omegaMin>0&&omegaMax<2;
  if(mode=="uniform"&&nuMax!=0)sgs::nrcsmError("uniform acceleration generated artificial SGS viscosity");
  if(singleton::mpi().isMainProcessor()) {
    if(!dump.empty()){std::ofstream f(dump,std::ios::binary);f.write(reinterpret_cast<const char*>(populations.data()),populations.size()*sizeof(T));}
    std::cout<<std::setprecision(17)<<"NRCSM_RESULT {\"q\":"<<Q<<",\"forced\":"<<FORCED<<",\"enabled\":"<<ENABLED<<",\"wall\":"<<wall<<",\"steps\":"<<steps<<",\"grid\":"<<n<<",\"gradient_error\":"<<gradientError<<",\"nu_error\":"<<nuError<<",\"rate_error\":"<<rateError<<",\"molecular_error\":"<<molecularError<<",\"molecular_checked\":"<<ENABLED<<",\"mass_error\":"<<mass<<",\"momentum_error\":"<<momentum<<",\"rho_min\":"<<rhoMin<<",\"rho_max\":"<<rhoMax<<",\"mach_max\":"<<mach<<",\"nu_max\":"<<nuMax<<",\"omega_min\":"<<omegaMin<<",\"omega_max\":"<<omegaMax<<",\"seconds\":"<<seconds<<",\"mlups\":"<<(T(n)*ny*n*(steps-2)/seconds/1e6)<<",\"pass\":"<<(pass?"true":"false")<<"}\n";
  }
  return pass?0:1;
}
template<int Q,bool FORCED>int select(bool enabled,int n,int steps,bool wall,T c,const std::string& mode,const std::string& dump){return enabled?run<Q,FORCED,true>(n,steps,wall,c,mode,dump):run<Q,FORCED,false>(n,steps,wall,c,mode,dump);}
int main(int argc,char** argv) {
  olb::initialize(&argc,&argv,false,false);
  if(argc<7)return 2;
  int q=std::stoi(argv[1]);bool forced=std::stoi(argv[2]),wall=std::stoi(argv[3]),enabled=std::stoi(argv[4]);T c=std::stod(argv[5]);std::string mode=argv[6],dump=argc>7?argv[7]:"";int n=argc>8?std::stoi(argv[8]):8,steps=argc>9?std::stoi(argv[9]):8;
  if(n<4||n>24||steps<4||steps>24)return 2;
  try {
    if(q==19)return forced?select<19,true>(enabled,n,steps,wall,c,mode,dump):select<19,false>(enabled,n,steps,wall,c,mode,dump);
    if(q==27)return forced?select<27,true>(enabled,n,steps,wall,c,mode,dump):select<27,false>(enabled,n,steps,wall,c,mode,dump);
  }catch(const std::exception& e){olb::sgs::nrcsmError(e.what());}
  return 2;
}
