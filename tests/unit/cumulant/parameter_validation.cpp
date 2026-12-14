// SPDX-License-Identifier: GPL-2.0-or-later
// Input checks through actual OpenLB APIs, including post-initialization changes.
#include "olb3D.h"
#include "olb3D.hh"
#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using T=double;
using D=olb::descriptors::D3Q27<olb::descriptors::FORCE,olb::descriptors::tag::CUM,
  olb::cumulant::ADVECTION_FLUX,olb::cumulant::ADVECTION_CORRECTION,olb::cumulant::FD_DOMAIN>;
struct Options {
  std::map<std::string,std::string> v;
  std::string s(std::string k,std::string d="")const{auto i=v.find(k);return i==v.end()?d:i->second;}
  T f(std::string k,T d)const{return std::stod(s(k,std::to_string(d)));}
  int i(std::string k,int d=0)const{return std::stoi(s(k,std::to_string(d)));}
};
template <class MODEL> int diagnostics(const Options& o) {
  const T w1=o.f("w1",1.9),w2=o.f("w2",1.);
  const std::array<T,3> limits{o.f("l3",.01),o.f("l4",.02),o.f("l5",.03)};
  const auto p=olb::cumulant::validateParameters<MODEL,D>(w1,w2,limits);
  if constexpr(MODEL::limited) {
    if(o.i("density"))olb::cumulant::validateLimiterScale(o.f("rho",1.),limits,o.f("bound",0.));
  }
  std::cout<<"DIAG ";
  for(T x:{p.coefficients.omega3,p.coefficients.omega4,p.coefficients.omega5,p.coefficients.A,p.coefficients.B})std::cout<<x<<' ';
  std::cout<<p.sigma1<<' '<<p.sigma2<<' '<<p.separation1<<' '<<p.separation4<<' '
    <<p.conditionSigmaA<<' '<<p.conditionSigmaB<<' '<<p.conditionOmegaA<<' '<<p.conditionOmegaB<<' '
    <<p.roundoffIndicator<<' '<<p.warning<<'\n';
  return 0;
}

template <class MODEL,bool BULK> int application(const Options& o) {
  using namespace olb;
  using DY=std::conditional_t<BULK,ForcedCUMWithBulkDynamics<T,D,momenta::BulkTuple,MODEL>,
                                  ForcedCUMdynamics<T,D,momenta::BulkTuple,MODEL>>;
  const int blocks=o.i("blocks",1),steps=o.i("steps",3);
  CuboidDecomposition<T,3> cuboids({0,0,0},T(1),{12,8,6},blocks);cuboids.setPeriodicity({true,true,true});
  HeuristicLoadBalancer<T> load(cuboids);SuperGeometry<T,3> geometry(cuboids,load,2);
  for(int b=0;b<load.size();++b)geometry.getBlockGeometry(b).forCoreSpatialLocations([&](LatticeR<3> p){geometry.getBlockGeometry(b).set(p,1);});
  geometry.communicate();SuperLattice<T,D> lattice(cuboids,load,2);
  if(o.i("no_introspection"))for(int b=0;b<load.size();++b)lattice.getBlock(b).setIntrospectability(false);
  lattice.setUnitConverter(T(1),T(1),T(12),T(.05),T(.01),T(1));lattice.setStatisticsOff();
  lattice.template defineDynamics<DY>(geometry,1);
  const bool bgk=o.i("replace_bgk");
  if(bgk)lattice.template defineDynamics<BGKdynamics>(geometry,1);
  for(int b=0;b<load.size();++b) {
    auto& block=lattice.getBlock(b);
    block.forCoreSpatialLocations([&](LatticeR<3> loc){
      auto cell=block.get(loc);const T u[3]={.03+.001*loc[0],-.02+.001*loc[1],.01-.001*loc[2]};
      T rho=1.03,eq[27];typename DY::EquilibriumF().compute(cell,rho,u,eq);
      for(int q=0;q<27;++q)cell[q]=eq[q];
      cell.template setField<descriptors::FORCE>({2e-5,-1e-5,3e-5});
    });
  }
  auto snapshot=[&](){
    std::vector<T> out;
    for(int b=0;b<load.size();++b){auto& block=lattice.getBlock(b);block.forCoreSpatialLocations([&](LatticeR<3> p){
      auto cell=block.get(p);for(int q=0;q<27;++q)out.push_back(cell[q]);
      for(T x:cell.template getField<cumulant::ADVECTION_FLUX>())out.push_back(x);
      for(T x:cell.template getField<cumulant::ADVECTION_CORRECTION>())out.push_back(x);
    });}return out;
  };
  std::string phase="setting";auto before=snapshot();
  auto field=[&]<typename FIELD>(FieldD<T,D,FIELD> value){
    const std::string path=o.s("path","super");
    if(path=="super")lattice.template setParameter<FIELD>(value);
    else if(path=="dynamics")lattice.template setParameterOfDynamics<FIELD,DY>(std::move(value));
    else for(int b=0;b<load.size();++b){
      if(o.i("last_block") && b!=load.size()-1)continue;
      auto& block=lattice.getBlock(b);
      if(path=="block")block.template setParameter<FIELD>(value);
      else if(path=="abstract")DY().getParameters(block).template set<FIELD>(value);
      else {
        auto& cpu=lattice.template getBlock<ConcreteBlockLattice<T,D,Platform::CPU_SISD>>(b);
        auto& params=cpu.template getData<OperatorParameters<DY>>().parameters;
        if constexpr(D::template size<FIELD>()==1)params.template get<FIELD>()=value[0];
        else params.template get<FIELD>()=value;
      }
    }
  };
  auto set=[&](T w1,T w2,std::array<T,3> limits){
    field.template operator()<descriptors::OMEGA>(w1);
    if constexpr(BULK)field.template operator()<collision::CUM_BULK_OMEGA>(w2);
    if constexpr(MODEL::limited)field.template operator()<collision::CUM_LIMITER>({limits[0],limits[1],limits[2]});
  };
  const std::array<T,3> limits{o.f("l3",.01),o.f("l4",.02),o.f("l5",.03)};
  try {
    // Ensure all blocks have valid initial values before a last-block fixture.
    lattice.template setParameter<descriptors::OMEGA>(T(1.9));
    if constexpr(BULK)lattice.template setParameter<collision::CUM_BULK_OMEGA>(T(1.05));
    if constexpr(MODEL::limited)lattice.template setParameter<collision::CUM_LIMITER>({.01,.02,.03});
    if(!o.i("update") && (!o.i("rank_bad") || singleton::mpi().getRank()==1))set(o.f("w1",1.9),o.f("w2",1.05),limits);
    if constexpr(MODEL::advectionCorrection){if(!bgk)cumulant::installAdvectionCorrection<DY>(lattice,geometry);}
    phase="initialize";lattice.initialize();
    for(int step=0;step<steps;++step) {
      before=snapshot();
      if(step==1 && o.i("update")){
        phase="update_set";
        if(!o.i("rank_bad") || singleton::mpi().getRank()==1)set(o.f("w1",1.73),o.f("w2",.93),limits);
      }
      phase="before_use";
      if(o.i("explicit"))lattice.validateParameters();
      if constexpr(MODEL::advectionCorrection){if(o.i("prepare") && !bgk)cumulant::prepareAdvectionCorrection<DY>(lattice);}
      if(o.i("block_only")){for(int b=0;b<load.size();++b)lattice.getBlock(b).collide();}
      else if(o.i("collide_only"))lattice.collide();
      else lattice.collideAndStream();
    }
    auto values=snapshot();
    const std::string path=o.s("output");
    if(!path.empty()){std::ofstream out(path+".rank"+std::to_string(singleton::mpi().getRank())+".bin",std::ios::binary);out.write(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(T));}
    std::cout<<"API_PASS "<<MODEL::name<<" values="<<values.size()<<"\n";
    return 0;
  } catch(const std::invalid_argument& e) {
    std::cerr<<"PARAMETER_ERROR phase="<<phase<<" model="<<MODEL::name<<" rank="<<singleton::mpi().getRank()
      <<" cells_unchanged="<<(before==snapshot())<<": "<<e.what()<<'\n';
    return 2;
  }
}

template<class MODEL>int dispatch(const Options& o){
  if(o.s("mode","api")=="diagnose")return diagnostics<MODEL>(o);
  if(o.s("mode")=="cache") {
    using DY=olb::CUMWithBulkDynamics<T,D,olb::momenta::BulkTuple,MODEL>;
    olb::ParametersOfDynamicsD<DY> p{};
    p.template set<olb::descriptors::OMEGA>(1.9);p.template set<olb::collision::CUM_BULK_OMEGA>(1.05);
    if constexpr(MODEL::limited)p.template set<olb::collision::CUM_LIMITER>({.01,.02,.03});
    olb::cumulant::ParameterValidator<T,MODEL,true> validate;
    validate(p);validate(p);
    if(validate.evaluationCount()!=1)return 7;
    p.template get<olb::descriptors::OMEGA>()=1.73;
    p.template get<olb::collision::CUM_BULK_OMEGA>()=.93;
    validate(p);validate(p);
    if(validate.evaluationCount()!=2)return 8;
    p.template get<olb::descriptors::OMEGA>()=2.;int failures=0;
    for(int i=0;i<2;++i){try{validate(p);}catch(const std::invalid_argument&){++failures;}}
    if(failures!=2 || validate.evaluationCount()!=2)return 9;
    std::cout<<"CACHE_PASS evaluations=2 rejected=2\n";return 0;
  }
  return o.i("fixed_bulk")?application<MODEL,false>(o):application<MODEL,true>(o);
}
int main(int argc,char**argv){
  Options o;for(int i=1;i+1<argc;i+=2)o.v[std::string(argv[i]).substr(2)]=argv[i+1];
  olb::initialize(&argc,&argv,false,false);std::cout<<std::setprecision(21);
  try {
    const auto model=o.s("model","K17");
    int result=3;
    if(model=="K15")result=dispatch<olb::cumulant::K15>(o);else if(model=="K17")result=dispatch<olb::cumulant::K17>(o);
    else if(model=="K17L")result=dispatch<olb::cumulant::K17L>(o);else if(model=="KF3")result=dispatch<olb::cumulant::KF3>(o);
    else if(model=="KF3L")result=dispatch<olb::cumulant::KF3L>(o);
    if(result==2 && olb::singleton::mpi().getSize()>1)olb::singleton::exit(2);
    return result;
  }catch(const std::invalid_argument& e){
    std::cerr<<"PARAMETER_ERROR "<<e.what()<<'\n';
    if(olb::singleton::mpi().getSize()>1)olb::singleton::exit(2);
    return 2;
  }
  return 3;
}
