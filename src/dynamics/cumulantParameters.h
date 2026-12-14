// SPDX-License-Identifier: GPL-2.0-or-later
// Host-side checks for CUM parameters; collision arithmetic is unchanged.
#ifndef OLB_CUMULANT_PARAMETERS_H
#define OLB_CUMULANT_PARAMETERS_H

#include "collisionCUM.h"
#include "communication/mpiManager.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace olb::cumulant {

template <typename T> struct ParameterDiagnostics {
  Coefficients<T> coefficients;
  long double sigma1{},sigma2{},separation1{},separation4{};
  long double conditionSigmaA{},conditionSigmaB{},conditionOmegaA{},conditionOmegaB{};
  long double roundoffIndicator{};
  bool warning=false;
};

namespace detail {

// Preflight the same binary64 expression tree without executing a division by
// zero or an overflowing operation. Used only when parameter values change.
template <typename T> struct CheckedParameter {
  T value{};
  const char** stage=nullptr;
  CheckedParameter(T v=0,const char** s=nullptr):value(v),stage(s) { }
  static CheckedParameter operation(CheckedParameter a,CheckedParameter b,char op) {
    const char** context=a.stage ? a.stage : b.stage;
    const auto fail=[&](const char* why) {
      throw std::invalid_argument(std::string(context ? *context : "coefficient")+": "+why);
    };
    if (op=='/' && b.value==T(0)) fail("zero denominator in working precision");
    const long double x=a.value,y=b.value;
    const long double result=op=='+' ? x+y : op=='-' ? x-y : op=='*' ? x*y : x/y;
    if (!std::isfinite(result) || std::fabs(result)>std::numeric_limits<T>::max()) {
      fail("non-finite or unrepresentable coefficient intermediate");
    }
    const T v=op=='+' ? a.value+b.value : op=='-' ? a.value-b.value
              : op=='*' ? a.value*b.value : a.value/b.value;
    if (!std::isfinite(v)) fail("non-finite coefficient intermediate");
    return {v,context};
  }
  friend CheckedParameter operator+(CheckedParameter a,CheckedParameter b) {return operation(a,b,'+');}
  friend CheckedParameter operator-(CheckedParameter a,CheckedParameter b) {return operation(a,b,'-');}
  friend CheckedParameter operator*(CheckedParameter a,CheckedParameter b) {return operation(a,b,'*');}
  friend CheckedParameter operator/(CheckedParameter a,CheckedParameter b) {return operation(a,b,'/');}
  friend CheckedParameter operator-(CheckedParameter a) {return CheckedParameter(0)-a;}
};

template <typename T>
void preflightDiffusion(T omega1,T omega2) {
  using C=CheckedParameter<T>;
  const char* phase="sigma1";
  const C w1(omega1,&phase),w2(omega2,&phase);
  const C s=(C(2)-w1)/(C(2)*w1);
  phase="sigma2";const C t=(C(2)-w2)/(C(2)*w2);
  phase="omega3 numerator";const C n3=C(8)*s*(C(5)*t+s);
  phase="omega4 numerator";const C n4=C(8)*s*(t-C(7)*s);
  phase="omega5 numerator";const C ss=s*s,tt=t*t,st=s*t;
  const C n5=C(24)*s*(C(2)*tt+C(9)*st+ss);
  phase="omega3";const C r3=n3/(C(2)*t+s+C(.5)*n3);
  phase="omega4";const C r4=n4/(C(2)*t-C(5)*s+C(.5)*n4);
  phase="omega5";const C r5=n5/(C(8)*tt+C(17)*st+C(2)*ss+C(.5)*n5);
  phase="A/B denominator (sigma2-sigma1)*(4*sigma2-sigma1)";
  const C denominator=((w1-w2)/(w1*w2))*(C(4)*t-s);
  phase="A";const C a=-C(2)*(tt-C(3)*st-ss)/denominator;
  phase="B";const C b=C(2)*(tt+C(16)*st+ss)/(C(3)*denominator);
  (void)r3;(void)r4;(void)r5;(void)a;(void)b;
}

template <typename T>
std::string context(const char* model,T w1,T w2) {
  std::ostringstream out;out<<std::setprecision(std::numeric_limits<T>::max_digits10)
    <<model<<": omega1="<<w1<<", omega2="<<w2;
  if (std::isfinite(w1) && w1>T(0)) out<<", sigma1="<<(2.L-w1)/(2.L*w1);
  if (std::isfinite(w2) && w2>T(0)) out<<", sigma2="<<(2.L-w2)/(2.L*w2);
  return out.str();
}
} // namespace detail

/** Validate the configured model, without modifying any input or coefficient.
 * Errors: invalid base rates/limits, zero denominators, non-finite arithmetic,
 * or computed omega3..5 outside the strict open interval (0,2).
 * Warnings only: scaled pole/absolute-coefficient sensitivity * epsilon >=
 * sqrt(epsilon). Omega-coordinate sensitivity is reported, but is not alone a
 * warning trigger: representable low-viscosity inputs near two remain valid.
 */
template <typename MODEL, typename DESCRIPTOR, typename T>
ParameterDiagnostics<T> validateParameters(T w1,T w2,const std::array<T,3>& limits={}, T gr=T(0)) {
  static_assert(std::is_floating_point_v<T>,"Host scalar parameter validation only");
  ParameterDiagnostics<T> info;
  const std::string prefix=detail::context(MODEL::name,w1,w2);
  auto fail=[&](const std::string& why) {throw std::invalid_argument(prefix+": "+why);};
  if (!std::isfinite(w1) || !(w1>T(0) && w1<T(2))) fail("omega1 must be finite and in (0,2)");
  if (!std::isfinite(w2) || !(w2>T(0) && w2<T(2))) fail("omega2 must be finite and in (0,2)");
  if constexpr (MODEL::limited) {
    for (int i=0;i<3;++i) {
      if (!std::isfinite(limits[i]) || !(limits[i]>T(0))) {
        fail("lambda"+std::to_string(i+3)+" must be finite and >0");
      }
    }
  }
  if constexpr (usesGR<MODEL>) {
    if (!std::isfinite(gr) || gr<T(0)) fail("C_omega must be finite and >=0");
  }
  info.sigma1=(2.L-w1)/(2.L*w1);info.sigma2=(2.L-w2)/(2.L*w2);
  if constexpr (MODEL::optimizedDiffusion) {
    const long double x=w1,y=w2;
    const long double gap1=(x-y)/(x*y);
    // Error-free product-plus-sum evaluation is valuable only for the host
    // diagnostic: it resolves the nearly cancelled pole relation for double
    // inputs. The production double coefficient expressions remain untouched.
    const long double gap4=std::fma(-3.L*x,y,8.L*x-2.L*y)/(2.L*x*y);
    if (w1==w2) fail("A/B: sigma1=sigma2 is a mathematical pole; require omega1 != omega2");
    const long double ratio=info.sigma2/info.sigma1;
    if (ratio>2.5L && ratio<7.L) {
      fail("omega4 is outside (0,2): 2.5 < sigma2/sigma1 < 7");
    }
    try {detail::preflightDiffusion(w1,w2);}
    catch (const std::invalid_argument& error) {
      std::ostringstream cause;cause<<error.what()<<"; extended 4*sigma2-sigma1="
        <<std::setprecision(21)<<gap4;
      fail(cause.str());
    }
    info.coefficients=cum<DESCRIPTOR>::parameterizationDiffusion(w1,w2);
    const auto& c=info.coefficients;
    const T values[5]={c.omega3,c.omega4,c.omega5,c.A,c.B};
    const char* names[5]={"omega3","omega4","omega5","A","B"};
    for (int i=0;i<5;++i) {
      if (!std::isfinite(values[i])) fail(std::string(names[i])+" is not finite");
      if (i<3 && !(values[i]>T(0) && values[i]<T(2))) {
        std::ostringstream reason;reason<<"computed "<<names[i]<<"="<<std::setprecision(17)<<values[i]
          <<" is outside (0,2)";
        if (i==1) reason<<"; sigma2/sigma1="<<info.sigma2/info.sigma1
                        <<" (2.5<ratio<7 is inadmissible; endpoints are excluded)";
        fail(reason.str());
      }
    }
    const long double s=info.sigma1,t=info.sigma2,r=t/s;
    info.separation1=std::fabs(gap1)/(t+s);
    info.separation4=std::fabs(gap4)/(4*t+s);
    const long double d=(gap1/s)*(gap4/s),r2=r*r;
    const long double da=(-14*r2-20*r+16)/(d*d),db=(-46*r2-4*r+14)/(d*d);
    // Normalize the mathematical sensitivity by its extended-precision value,
    // not by an already rounded double A/B (which can be inaccurate at a pole).
    const long double scaleA=std::max(1.L,std::fabs(-2*(r2-3*r-1)/d));
    const long double scaleB=std::max(1.L,std::fabs(2*(r2+16*r+1)/(3*d)));
    info.conditionSigmaA=2*r*std::fabs(da)/scaleA;
    info.conditionSigmaB=2*r*std::fabs(db)/scaleB;
    const long double inputScale=r/(s*w1)+1/(s*w2);
    info.conditionOmegaA=std::fabs(da)*inputScale/scaleA;
    info.conditionOmegaB=std::fabs(db)*inputScale/scaleB;
    const long double poleCondition=1/info.separation1+1/info.separation4;
    info.roundoffIndicator=std::numeric_limits<T>::epsilon()*std::max({poleCondition,info.conditionSigmaA,info.conditionSigmaB});
    info.warning=!std::isfinite(info.roundoffIndicator)
              || info.roundoffIndicator>=std::sqrt(static_cast<long double>(std::numeric_limits<T>::epsilon()));
  }
  return info;
}

/// Optional diagnostic when the caller knows a density and third-mode bound.
/// No density scan or new check is inserted into the cell collision loop.
template <typename T>
void validateLimiterScale(T rho,const std::array<T,3>& limits,T magnitudeBound=T(0)) {
  if (!std::isfinite(rho) || !(rho>T(0)) || !std::isfinite(magnitudeBound) || magnitudeBound<T(0)) {
    throw std::invalid_argument("CUM limiter: rho must be finite and >0; magnitude bound finite and >=0");
  }
  for (int i=0;i<3;++i) {
    if (!std::isfinite(limits[i]) || !(limits[i]>T(0))) throw std::invalid_argument("CUM limiter: lambda must be finite and >0");
    const long double scale=static_cast<long double>(rho)*limits[i];
    if (scale>std::numeric_limits<T>::max() || scale<=static_cast<long double>(std::numeric_limits<T>::denorm_min())/2
        || scale+magnitudeBound>std::numeric_limits<T>::max()) {
      throw std::invalid_argument("CUM limiter: rho*lambda"+std::to_string(i+3)+" or its denominator is not representable");
    }
  }
}

template <typename T, typename MODEL, bool CONFIGURABLE_BULK>
class ParameterValidator {
  std::array<T,6> _last{};
  bool _validated=false;
  std::size_t _evaluations=0;
public:
  std::size_t evaluationCount() const {return _evaluations;}
  template <typename PARAMETERS>
  void operator()(PARAMETERS& params) {
    std::array<T,6> current{params.template get<descriptors::OMEGA>(),T(1),T(0),T(0),T(0)};
    if constexpr (CONFIGURABLE_BULK) current[1]=params.template get<collision::CUM_BULK_OMEGA>();
    if constexpr (MODEL::limited) {
      const auto lambda=params.template get<collision::CUM_LIMITER>();
      for (int i=0;i<3;++i) current[i+2]=lambda[i];
    }
    if constexpr (usesGR<MODEL>) current[5]=params.template get<collision::CUM_GR_COEFFICIENT>();
    if (_validated && current==_last) return;
    const auto diagnostics=validateParameters<MODEL,typename PARAMETERS::descriptor_t>(
      current[0],current[1],std::array<T,3>{current[2],current[3],current[4]},current[5]);
    if (diagnostics.warning) {
      // OstreamManager suppresses non-root output by default. A condition that
      // occurs on just one rank must still be diagnosed, without changing the
      // application's global multiOutput setting.
      std::ostringstream out;
      out<<"[CumulantParameters rank="<<singleton::mpi().getRank()<<"] ";
      out<<"WARNING "<<detail::context(MODEL::name,current[0],current[1])
         <<": ill-conditioned optimized coefficients; scaled sigma condition A/B="
         <<diagnostics.conditionSigmaA<<'/'<<diagnostics.conditionSigmaB
         <<", scaled omega condition A/B="<<diagnostics.conditionOmegaA<<'/'<<diagnostics.conditionOmegaB
         <<", epsilon*condition indicator="<<diagnostics.roundoffIndicator
         <<" >= sqrt(epsilon); finite admissible inputs retained";
      std::cerr<<out.str()<<std::endl;
    }
    _last=current;_validated=true;++_evaluations;
  }
};
} // namespace olb::cumulant
#endif
