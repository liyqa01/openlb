// SPDX-License-Identifier: GPL-2.0-or-later
// Small actual SuperLattice/MPI/backend checks. No long flow calculation.
#include "olb3D.h"
#include "olb3D.hh"
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using T=double;
using R=std::array<int,3>;
using G=std::array<T,9>;
constexpr int NX=12,NY=10,NZ=8;
constexpr T PI=3.141592653589793238462643383279502884;
struct RuntimeVelocityStage {};

template<int Q> using Descriptor=std::conditional_t<Q==19,
  olb::descriptors::D3Q19<olb::descriptors::FORCE,olb::descriptors::VELO_GRAD,
    olb::descriptors::VELOCITY,olb::descriptors::OMEGA,olb::descriptors::EFFECTIVE_OMEGA>,
  olb::descriptors::D3Q27<olb::descriptors::FORCE,olb::descriptors::VELO_GRAD,
    olb::descriptors::VELOCITY,olb::descriptors::OMEGA,olb::descriptors::EFFECTIVE_OMEGA>>;

R wrap(R r,bool wall) {
  const int n[3]={NX,NY,NZ};
  for(int d=0;d<3;++d) if(!wall || d!=1) r[d]=(r[d]%n[d]+n[d])%n[d];
  return r;
}
int index(const R& r) {return (r[0]*NY+r[1])*NZ+r[2];}
T phase(const R& r) {return 2*PI*(T(r[0])/NX+T(r[1])/NY+T(r[2])/NZ);}

std::array<T,3> velocity(R r,int round,bool wall) {
  r=wrap(r,wall);
  const T scale=round==0 ? 1 : round==1 ? .8 : 1.2;
  const T x=2*PI*r[0]/NX,y=2*PI*r[1]/NY,z=2*PI*r[2]/NZ;
  if(wall) {
    // Exact no-slip at y=0. Polynomial y dependence makes the wall derivative
    // an exact second-order one-sided witness; no wall-flow accuracy is claimed.
    const T yy=r[1], a=.0015*scale,c=.0011*scale;
    return {a*std::sin(x)*yy,
      -.5*(a*(2*PI/NX)*std::cos(x)-c*(2*PI/NZ)*std::sin(z))*yy*yy,
      c*std::cos(z)*yy};
  }
  const T a=.015*scale;
  return {a*std::sin(x)*std::cos(y)+.4*a*std::sin(z),
          .6*a*std::sin(y)*std::cos(z)+.3*a*std::cos(x),
          .8*a*std::sin(z)*std::cos(x)+.2*a*std::cos(y)};
}

G suppliedGradient(const R& r,int round) {
  if((r[0]+r[1]+r[2]+round)%7==0) return {};
  const T p=phase(r),a=.02*(round==0 ? 1 : round==1 ? .8 : 1.2);
  return {a*std::sin(p),a*.7*std::cos(p),a*.3,
          -a*.4,a*.6*std::sin(p+.3),a*.2*std::cos(p),
          a*.5*std::cos(p-.1),-a*.35,-a*(std::sin(p)+.6*std::sin(p+.3))};
}

G sampledGradient(const R& r,int round,bool wall) {
  G g{};
  for(int d=0;d<3;++d) {
    R rp=r,rm=r; ++rp[d];--rm[d];
    if(wall && d==1 && (r[1]==0 || r[1]==NY-1)) {
      const int sign=r[1]==0 ? 1 : -1;
      R r1=r,r2=r;r1[d]+=sign;r2[d]+=2*sign;
      const auto a=velocity(r,round,wall),b=velocity(r1,round,wall),c=velocity(r2,round,wall);
      for(int j=0;j<3;++j)g[j*3+d]=sign*(-3*a[j]+4*b[j]-c[j])/2;
    } else {
      const auto a=velocity(rp,round,wall),b=velocity(rm,round,wall);
      for(int j=0;j<3;++j)g[j*3+d]=(a[j]-b[j])/2;
    }
  }
  return g;
}

// Independent long-double matrix arithmetic, away from numerical extremes.
T oracleOmega(const G& g,T omega,T cw) {
  long double s[3][3]{},h[3][3]{},d[3][3]{};
  long double tr=0,a=0,b=0;
  for(int i=0;i<3;++i)for(int j=0;j<3;++j) {
    s[i][j]=(static_cast<long double>(g[i*3+j])+g[j*3+i])/2;
    for(int k=0;k<3;++k)h[i][j]+=static_cast<long double>(g[i*3+k])*g[k*3+j];
  }
  for(int i=0;i<3;++i)tr+=h[i][i];
  for(int i=0;i<3;++i)for(int j=0;j<3;++j) {
    d[i][j]=(h[i][j]+h[j][i])/2-(i==j ? tr/3 : 0);
    a+=s[i][j]*s[i][j];b+=d[i][j]*d[i][j];
  }
  const long double den=std::pow(a,2.5L)+std::pow(b,1.25L);
  const long double nu=den==0 ? 0 : static_cast<long double>(cw)*cw*std::pow(b,1.5L)/den;
  return static_cast<T>(1/(1/static_cast<long double>(omega)+3*nu));
}

template<typename D,typename CELL>
void seed(CELL& cell,const R& r,int round,bool forced) {
  using namespace olb;
  const T p=phase(r),rho=1+.001*std::cos(p);
  const T u[3]={.012*std::sin(p),.009*std::cos(p),.005*std::sin(p+.3)};
  const T u2=u[0]*u[0]+u[1]*u[1]+u[2]*u[2];
  for(unsigned q=0;q<D::q;++q) {
    T cu=0;for(int j=0;j<3;++j)cu+=descriptors::c<D>(q,j)*u[j];
    const int cx=descriptors::c<D>(q,0),cy=descriptors::c<D>(q,1);
    cell[q]=descriptors::t<T,D>(q)*(rho*(1+3*cu+4.5*cu*cu-1.5*u2)-1)
      +.0002*std::cos(p+.1*round)*descriptors::t<T,D>(q)*(cx*cx-cy*cy);
  }
  cell.template setField<descriptors::FORCE>(forced
    ? FieldD<T,D,descriptors::FORCE>{2e-5*(1+.1*std::sin(p)),-1e-5,3e-5*std::cos(p)}
    : FieldD<T,D,descriptors::FORCE>{0,0,0});
  cell.template setField<descriptors::OMEGA>(.91+.001*std::cos(p));
  cell.template setField<descriptors::EFFECTIVE_OMEGA>(.82);
}

template<int Q,bool FORCED>
int run(const std::string& platform,const std::string& scenario,int blocks) {
  using namespace olb;
  using D=Descriptor<Q>;
  using DY=std::conditional_t<FORCED,
    dynamics::Tuple<T,D,momenta::BulkTuple,equilibria::SecondOrder,
                    collision::WaleEffectiveOmega<collision::BGK>,forcing::Guo<>>,
    WALEBGKdynamics<T,D>>;
  using REF=std::conditional_t<FORCED,ForcedBGKdynamics<T,D>,BGKdynamics<T,D>>;
  using WALE=WALEBGKdynamics<T,D>;
  #ifndef RUNTIME_BEFORE_CONTROL
  static_assert(!DY::is_vectorizable,"Expected documented scalar fallback for WALE");
  #endif
  const bool wall=scenario=="wall", supplied=scenario=="supplied";
  CuboidDecomposition<T,3> cuboids({0,0,0},1.,{NX,NY,NZ},blocks);
  cuboids.setPeriodicity({true,!wall,true});
  HeuristicLoadBalancer<T> load(cuboids);
  for(int iC=0;iC<load.size();++iC) {
    #ifdef PLATFORM_CPU_SIMD
    load.setPlatform(iC,platform=="simd" ? Platform::CPU_SIMD : Platform::CPU_SISD);
    #else
    if(platform!="sisd")return 3;
    load.setPlatform(iC,Platform::CPU_SISD);
    #endif
  }
  SuperGeometry<T,3> geometry(cuboids,load,2);
  for(int iC=0;iC<load.size();++iC) {
    auto& geo=geometry.getBlockGeometry(iC);
    geo.forCoreSpatialLocations([&](LatticeR<3> loc) {
      const auto p=geo.getPhysR(loc);
      geo.set(loc,wall && (std::round(p[1])==0 || std::round(p[1])==NY-1) ? 2 : 1);
    });
  }
  geometry.communicate();
  SuperLattice<T,D> lattice(cuboids,load,2);
  lattice.setUnitConverter(1.,1.,T(NX),.05,(1/1.6-.5)/3,1.);
  lattice.template defineDynamics<DY>(geometry,1);
  if(wall)lattice.template defineDynamics<BounceBack>(geometry,2);
  lattice.setStatisticsOff();
  lattice.template setParameter<descriptors::OMEGA>(1.6);
  lattice.template setParameter<collision::LES::SMAGORINSKY>(.5);
  auto& communicator=lattice.getCommunicator(RuntimeVelocityStage{});
  communicator.template requestField<descriptors::VELOCITY>();
  communicator.requestOverlap(2);
  communicator.exchangeRequests();
  lattice.initialize();

  int failures=0,cells=0,wallCells=0,adjacentPositive=0;
  T maxPopulationError=0,maxGradientError=0,maxOmegaError=0,maxParameterError=0,maxFieldError=0;
  T wallNu=0,adjacentNu=0,popChecksum=0,gradientChecksum=0;
  for(int round=0;round<3;++round) {
    const T omega=round==0 ? 1.6 : round==1 ? 1.3 : 1.7;
    const T cw=round==0 ? .5 : round==1 ? .27 : .41;
    if(round>0) {
      lattice.template setParameter<descriptors::OMEGA>(omega);
      lattice.template setParameter<collision::LES::SMAGORINSKY>(cw);
    }
    for(int iC=0;iC<load.size();++iC) {
      auto& block=lattice.getBlock(iC);
      block.forSpatialLocations([&](LatticeR<3> loc) {
        auto cell=block.get(loc);cell.template setField<descriptors::VELOCITY>({-99,-98,-97});
      });
      block.forCoreSpatialLocations([&](LatticeR<3> loc) {
        const auto p=geometry.getBlockGeometry(iC).getPhysR(loc);
        const R r={int(std::round(p[0])),int(std::round(p[1])),int(std::round(p[2]))};
        auto cell=block.get(loc);seed<D>(cell,r,round,FORCED);
        const auto v=velocity(r,round,wall);
        cell.template setField<descriptors::VELOCITY>({v[0],v[1],v[2]});
      });
    }
    // Unconditional stage communication; do not rely on lazy Full dirty flags.
    communicator.communicate();
    for(int iC=0;iC<load.size();++iC) {
      auto& block=lattice.getBlock(iC);
      block.forCoreSpatialLocations([&](LatticeR<3> loc) {
        const auto p=geometry.getBlockGeometry(iC).getPhysR(loc);
        const R r={int(std::round(p[0])),int(std::round(p[1])),int(std::round(p[2]))};
        auto cell=block.get(loc);G g{};
        if(supplied)g=suppliedGradient(r,round);
        else for(int d=0;d<3;++d) {
          if(wall && d==1 && (r[1]==0 || r[1]==NY-1)) {
            const int sign=r[1]==0 ? 1 : -1;auto l1=loc,l2=loc;l1[d]+=sign;l2[d]+=2*sign;
            const auto a=cell.template getField<descriptors::VELOCITY>();
            const auto b=block.get(l1).template getField<descriptors::VELOCITY>();
            const auto c=block.get(l2).template getField<descriptors::VELOCITY>();
            for(int j=0;j<3;++j)g[j*3+d]=sign*(-3*a[j]+4*b[j]-c[j])/2;
          } else {
            auto lp=loc,lm=loc;++lp[d];--lm[d];
            const auto a=block.get(lp).template getField<descriptors::VELOCITY>();
            const auto b=block.get(lm).template getField<descriptors::VELOCITY>();
            for(int j=0;j<3;++j)g[j*3+d]=(a[j]-b[j])/2;
          }
        }
        const G expected=supplied ? suppliedGradient(r,round) : sampledGradient(r,round,wall);
        for(int k=0;k<9;++k)maxGradientError=std::max(maxGradientError,std::abs(g[k]-expected[k]));
        cell.template setField<descriptors::VELO_GRAD>(FieldD<T,D,descriptors::VELO_GRAD>(g.data()));
        ParametersOfOperatorD<T,D,WALE> params;
        params.template set<descriptors::OMEGA>(omega);
        params.template set<collision::LES::SMAGORINSKY>(cw);
        const T actual=typename WALE::CollisionO().computeEffectiveOmega(cell,params);
        const T ref=oracleOmega(expected,omega,cw);
        maxOmegaError=std::max(maxOmegaError,std::abs(actual-ref));
        gradientChecksum+=(round+1)*(index(r)+1)*ref;
        if(wall && r[1]==0) {++wallCells;wallNu=std::max(wallNu,std::abs((1/actual-1/omega)/3));}
        if(wall && r[1]==1) {
          const T nu=(1/actual-1/omega)/3;adjacentNu+=nu;if(nu>1e-15)++adjacentPositive;
        }
      });
    }
    std::vector<T> expectedPops(NX*NY*NZ*Q);
    for(int x=0;x<NX;++x)for(int y=0;y<NY;++y)for(int z=0;z<NZ;++z) {
      const R r={x,y,z};CellD<T,D> c;seed<D>(c,r,round,FORCED);
      const G g=supplied ? suppliedGradient(r,round) : sampledGradient(r,round,wall);
      ParametersOfOperatorD<T,D,REF> params;
      params.template set<descriptors::OMEGA>(oracleOmega(g,omega,cw));
      REF().collide(c,params);
      for(int q=0;q<Q;++q)expectedPops[index(r)*Q+q]=c[q];
    }
    if(wall)for(int iC=0;iC<load.size();++iC)lattice.getBlock(iC).collide();
    else lattice.collideAndStream();
    lattice.setProcessingContext(ProcessingContext::Evaluation);
    for(int iC=0;iC<load.size();++iC) {
      auto& block=lattice.getBlock(iC);
      const auto& params=DY().getParameters(block);
      maxParameterError=std::max(maxParameterError,std::abs(params.template get<descriptors::OMEGA>()-omega));
      maxParameterError=std::max(maxParameterError,std::abs(params.template get<collision::LES::SMAGORINSKY>()-cw));
      block.forCoreSpatialLocations([&](LatticeR<3> loc) {
        const auto p=geometry.getBlockGeometry(iC).getPhysR(loc);
        const R r={int(std::round(p[0])),int(std::round(p[1])),int(std::round(p[2]))};
        auto cell=block.get(loc);
        maxFieldError=std::max(maxFieldError,std::abs(cell.template getField<descriptors::OMEGA>()-(.91+.001*std::cos(phase(r)))));
        maxFieldError=std::max(maxFieldError,std::abs(cell.template getField<descriptors::EFFECTIVE_OMEGA>()-.82));
        if(wall && (r[1]==0 || r[1]==NY-1))return;
        ++cells;
        for(int q=0;q<Q;++q) {
          R source=r;if(!wall)for(int d=0;d<3;++d)source[d]-=descriptors::c<D>(q,d);
          source=wrap(source,wall);
          const T ref=expectedPops[index(source)*Q+q],err=std::abs(cell[q]-ref);
          maxPopulationError=std::max(maxPopulationError,err);
          if(err>3e-13)++failures;
          popChecksum+=(round+1)*(index(r)+1)*(q+1)*cell[q];
        }
      });
    }
    lattice.setProcessingContext(ProcessingContext::Simulation);
  }
  for(T* x : {&maxPopulationError,&maxGradientError,&maxOmegaError,&maxParameterError,&maxFieldError,&wallNu})
    singleton::mpi().reduceAndBcast(*x,MPI_MAX);
  for(T* x : {&adjacentNu,&popChecksum,&gradientChecksum})singleton::mpi().reduceAndBcast(*x,MPI_SUM);
  for(int* x : {&failures,&cells,&wallCells,&adjacentPositive})singleton::mpi().reduceAndBcast(*x,MPI_SUM);
  const bool ok=failures==0 && maxGradientError<1e-14 && maxOmegaError<3e-13
    && maxParameterError==0 && maxFieldError==0 && (!wall || (wallNu<1e-15 && adjacentPositive>0));
  if(singleton::mpi().isMainProcessor()) {
    std::cout<<std::setprecision(17)<<"RUNTIME_RESULT {\"q\":"<<Q<<",\"forced\":"<<FORCED
      <<",\"platform\":\""<<platform<<"\",\"scenario\":\""<<scenario<<"\",\"ranks\":"<<singleton::mpi().getSize()
      <<",\"blocks\":"<<blocks<<",\"rounds\":3,\"cells_checked\":"<<cells
      <<",\"population_failures\":"<<failures<<",\"max_population_error\":"<<maxPopulationError
      <<",\"max_gradient_error\":"<<maxGradientError<<",\"max_omega_error\":"<<maxOmegaError
      <<",\"max_parameter_error\":"<<maxParameterError<<",\"max_cell_field_error\":"<<maxFieldError
      <<",\"wall_cells_checked\":"<<wallCells<<",\"max_wall_nu\":"<<wallNu
      <<",\"adjacent_positive\":"<<adjacentPositive<<",\"adjacent_nu_sum\":"<<adjacentNu
      <<",\"population_checksum\":"<<popChecksum<<",\"gradient_checksum\":"<<gradientChecksum
      <<",\"pass\":"<<(ok ? "true" : "false")<<"}\n";
  }
  return ok ? 0 : 1;
}

int main(int argc,char** argv) {
  olb::initialize(&argc,&argv,false,false);
  if(argc!=6)return 2;
  const int q=std::stoi(argv[1]),forced=std::stoi(argv[2]),blocks=std::stoi(argv[5]);
  const std::string platform=argv[3],scenario=argv[4];
  if(q==19)return forced ? run<19,true>(platform,scenario,blocks) : run<19,false>(platform,scenario,blocks);
  if(q==27)return forced ? run<27,true>(platform,scenario,blocks) : run<27,false>(platform,scenario,blocks);
  return 2;
}
