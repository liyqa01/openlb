// SPDX-License-Identifier: GPL-2.0-or-later
// Small periodic single-phase example. All viscosity/time inputs are lattice units.
#include <olb.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>

using T = double;

struct Options {
  std::string model = "K17", regularization = "none", flow = "shear";
  std::string output, dump;
  int n = 16, steps = 40, blocks = 1;
  T nu = .02, bulk = 1, lambda[3] = {.01,.01,.01}, gr = 0;
};

Options parse(int argc, char** argv) {
  olb::CLIreader cli(argc,argv);
  const std::vector<std::string> keys = {"--model","--regularization","--flow",
    "--n","--steps","--blocks","--nu","--bulk","--lambda","--lambda3",
    "--lambda4","--lambda5","--gr-coefficient","--output","--dump-prefix"};
  for (int i=1; i<argc; i+=2) {
    if (std::find(keys.begin(),keys.end(),argv[i])==keys.end() || i+1==argc)
      throw std::invalid_argument("Unknown option or missing value: "+std::string(argv[i]));
  }
  auto number = [&](const char* key,T fallback) {
    if (!cli.contains(key)) return fallback;
    std::size_t used=0;const std::string value=cli[key];const T x=std::stod(value,&used);
    if (used!=value.size() || !std::isfinite(x)) throw std::invalid_argument(std::string(key)+" requires a finite number");
    return x;
  };
  auto integer = [&](const char* key,int fallback) {
    const T x=number(key,fallback);
    if (x!=std::floor(x) || x<0 || x>1000000) throw std::invalid_argument(std::string(key)+" requires a nonnegative integer");
    return int(x);
  };
  Options o;
  o.model=cli.getValueOrFallback<std::string>("--model",o.model);
  o.regularization=cli.getValueOrFallback<std::string>("--regularization",o.regularization);
  o.flow=cli.getValueOrFallback<std::string>("--flow",o.flow);
  o.output=cli.getValueOrFallback<std::string>("--output","");
  o.dump=cli.getValueOrFallback<std::string>("--dump-prefix","");
  o.n=integer("--n",o.n);o.steps=integer("--steps",o.steps);
  o.blocks=integer("--blocks",std::max(1,olb::singleton::mpi().getSize()));
  o.nu=number("--nu",o.nu);o.bulk=number("--bulk",o.bulk);
  if (o.n<8 || o.blocks<1 || o.nu<=0) throw std::invalid_argument("Require n>=8, blocks>=1 and nu>0");
  for (int j=0; j<3; ++j) {
    const std::string key="--lambda"+std::to_string(j+3);
    o.lambda[j]=number(key.c_str(),number("--lambda",.01));
  }
  o.gr=number("--gr-coefficient",1/(10*std::sqrt(T(3))*o.nu));
  if (o.model=="K17L" || o.model=="KF3L") {
    if (cli.contains("--regularization") && o.regularization!="soft")
      throw std::invalid_argument("K17L/KF3L already select soft regularization");
    o.regularization="soft";o.model.pop_back();
  }
  if (o.model=="K15" && o.regularization!="none")
    throw std::invalid_argument("K15 fixes third-order rates to one; select regularization none");
  if (o.flow!="shear" && o.flow!="tgv" && o.flow!="rest" && o.flow!="uniform")
    throw std::invalid_argument("flow must be shear, tgv, rest or uniform");
  if (!o.output.empty() && std::filesystem::exists(o.output))
    throw std::invalid_argument("Output already exists; choose a new --output path");
  return o;
}

template <typename MODEL>
void simulate(const Options& o) {
  using namespace olb;
  using Local = descriptors::D3Q27<descriptors::tag::CUM>;
  using Nonlocal = descriptors::D3Q27<descriptors::tag::CUM,
    cumulant::ADVECTION_FLUX,cumulant::ADVECTION_CORRECTION,cumulant::FD_DOMAIN>;
  using D = std::conditional_t<MODEL::advectionCorrection,Nonlocal,Local>;
  using DY = CUMWithBulkDynamics<T,D,momenta::BulkTuple,MODEL>;
  const T omega=1/(.5+3*o.nu), pi=std::acos(T(-1));
  cumulant::validateParameters<MODEL,D>(omega,o.bulk,{o.lambda[0],o.lambda[1],o.lambda[2]},o.gr);
  CuboidDecomposition<T,3> cuboids({0,0,0},T(1),{o.n,o.n,o.n},o.blocks);
  cuboids.setPeriodicity({true,true,true});
  HeuristicLoadBalancer<T> load(cuboids);
  SuperGeometry<T,3> geometry(cuboids,load,2);
  for (int b=0; b<load.size(); ++b) {
    auto& block=geometry.getBlockGeometry(b);
    block.forCoreSpatialLocations([&](LatticeR<3> p){block.set(p,1);});
  }
  geometry.communicate();
  SuperLattice<T,D> lattice(cuboids,load,2);
  lattice.setUnitConverter(T(1),T(1),T(o.n),T(.03),o.nu,T(1));
  lattice.setStatisticsOff();
  lattice.template defineDynamics<DY>(geometry,1);
  lattice.template setParameter<descriptors::OMEGA>(omega);
  lattice.template setParameter<collision::CUM_BULK_OMEGA>(o.bulk);
  if constexpr (MODEL::limited)
    lattice.template setParameter<collision::CUM_LIMITER>({o.lambda[0],o.lambda[1],o.lambda[2]});
  if constexpr (cumulant::usesGR<MODEL>)
    lattice.template setParameter<collision::CUM_GR_COEFFICIENT>(o.gr);
  for (int b=0; b<load.size(); ++b) {
    auto& block=lattice.getBlock(b);
    block.forCoreSpatialLocations([&](LatticeR<3> p) {
      const auto r=geometry.getBlockGeometry(b).getPhysR(p);
      const T x=2*pi*r[0]/o.n,y=2*pi*r[1]/o.n,z=2*pi*r[2]/o.n;
      T u[3]={0,0,0};
      if (o.flow=="shear") {u[0]=.01;u[1]=.02*std::sin(x);}
      if (o.flow=="uniform") {u[0]=.02;u[1]=-.01;u[2]=.005;}
      if (o.flow=="tgv") {u[0]=.02*std::sin(x)*std::cos(y)*std::cos(z);u[1]=-.02*std::cos(x)*std::sin(y)*std::cos(z);}
      block.get(p).iniEquilibrium(T(1),u);
    });
  }
  if constexpr (MODEL::advectionCorrection)
    cumulant::installAdvectionCorrection<DY>(lattice,geometry,{1});
  lattice.initialize();
  std::ofstream file;
  if (singleton::mpi().getRank()==0 && !o.output.empty()) {
    file.open(o.output);if (!file) throw std::runtime_error("Cannot open --output");
  }
  std::ostream& out=file.is_open() ? file : std::cout;
  if (singleton::mpi().getRank()==0)
    out << std::setprecision(17) << "step,mass,px,py,pz,energy,sine,cosine,H_rms,H_max\n";
  auto diagnostics = [&](int step) {
    T sums[9]={},maxH=0;
    for (int b=0; b<load.size(); ++b) {
      auto& block=lattice.getBlock(b);
      block.forCoreSpatialLocations([&](LatticeR<3> p) {
        auto cell=block.get(p);T rho,u[3];typename DY::MomentaF().computeRhoU(cell,rho,u);
        const auto r=geometry.getBlockGeometry(b).getPhysR(p);
        sums[0]+=rho;for(int d=0;d<3;++d)sums[d+1]+=rho*u[d];
        sums[4]+=.5*util::normSqr<T,3>(u);sums[5]+=u[1]*std::sin(2*pi*r[0]/o.n);sums[6]+=u[1]*std::cos(2*pi*r[0]/o.n);
        if constexpr (MODEL::advectionCorrection) {
          const auto h=cell.template getField<cumulant::ADVECTION_CORRECTION>();
          T norm=0;for(int d=0;d<3;++d)norm+=h[d]*h[d];
          sums[7]+=norm;maxH=std::max(maxH,std::sqrt(norm));
        }
        for(int q=0;q<27;++q)if (!std::isfinite(cell[q]))sums[8]+=1;
      });
    }
#ifdef PARALLEL_MODE_MPI
    for (T& value:sums) singleton::mpi().reduceAndBcast(value,MPI_SUM);
    singleton::mpi().reduceAndBcast(maxH,MPI_MAX);
#endif
    if (sums[8]) throw std::runtime_error("Non-finite population detected");
    if (singleton::mpi().getRank()==0) {
      out<<step;for(int j=0;j<7;++j)out<<','<<sums[j]/(o.n*o.n*o.n);
      out<<','<<std::sqrt(sums[7]/(o.n*o.n*o.n))<<','<<maxH<<'\n';
    }
  };
  diagnostics(0);
  for(int step=1;step<=o.steps;++step){lattice.collideAndStream();diagnostics(step);}
  if (!o.dump.empty()) {
    const std::string name=o.dump+".rank"+std::to_string(singleton::mpi().getRank())+".csv";
    if (std::filesystem::exists(name))throw std::runtime_error("Dump path already exists");
    std::ofstream dump(name);dump<<std::setprecision(17);
    for (int b=0;b<load.size();++b) {
      auto& block=lattice.getBlock(b);
      block.forCoreSpatialLocations([&](LatticeR<3> p) {
        auto cell=block.get(p);const auto r=geometry.getBlockGeometry(b).getPhysR(p);
        dump<<r[0]<<','<<r[1]<<','<<r[2];for(int q=0;q<27;++q)dump<<','<<cell[q];dump<<'\n';
      });
    }
  }
}

int main(int argc,char** argv) {
  olb::initialize(&argc,&argv,false,false);
  try {
    if (olb::CLIreader(argc,argv).contains("--help")) {
      if (olb::singleton::mpi().getRank()==0)
        std::cout<<"cumulant3d --model K15|K17|K17L|KF3|KF3L --regularization none|soft|gr\n"
          <<"  --flow shear|tgv|rest|uniform --n 16 --steps 40 --blocks 1\n"
          <<"  --nu .02 --bulk 1 --lambda .01 [--lambda3 L --lambda4 L --lambda5 L]\n"
          <<"  [--gr-coefficient C] [--output new.csv] [--dump-prefix new_path]\n";
      return 0;
    }
    const auto o=parse(argc,argv);
    using namespace olb::cumulant;
    if (o.model=="K15" && o.regularization=="none")simulate<K15>(o);
    else if (o.model=="K17" && o.regularization=="none")simulate<K17>(o);
    else if (o.model=="K17" && o.regularization=="soft")simulate<K17L>(o);
    else if (o.model=="K17" && o.regularization=="gr")simulate<K17GR>(o);
    else if (o.model=="KF3" && o.regularization=="none")simulate<KF3>(o);
    else if (o.model=="KF3" && o.regularization=="soft")simulate<KF3L>(o);
    else if (o.model=="KF3" && o.regularization=="gr")simulate<KF3GR>(o);
    else throw std::invalid_argument("Unknown model/regularization combination");
  } catch(const std::exception& e) {
    std::cerr<<"cumulant3d: "<<e.what()<<'\n';olb::singleton::exit(2);
  }
}
