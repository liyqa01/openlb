// SPDX-License-Identifier: GPL-2.0-or-later
#ifndef OLB_SGS_NRCSM_H
#define OLB_SGS_NRCSM_H

#include <cmath>
#include <limits>
#include <type_traits>

namespace olb::sgs {

template<typename T> struct NrcsmValues {
  T viscosity;   // lattice kinematic viscosity, Delta_LB=1
  T coefficient; // C1 |Q/E|^(3/2), not a squared Smagorinsky constant
  T structure;   // Q/E; zero is the diagnostic convention when E=0
};

/** Non-rotating coherent-structure model, full row-major g_ij=du_i/dx_j.
 * Kobayashi (2005), doi:10.1063/1.1874212;
 * Kobayashi, Nagare 29 (2010), 157-160, Eqs. (2), (5)-(8).
 * C=C1 |Q/E|^(3/2), C1=1/20. No rotating (1-F_CS) factor or clipping.
 * All contractions use g/max|g|, then restore the degree-one scale of nu.
 * Invalid inputs return NaN, which callers must diagnose, never zero.
 */
template<typename GRADIENT,typename T>
NrcsmValues<T> evaluateNrcsm(const GRADIENT& gradient,T coefficient=T(.05)) {
  static_assert(std::is_floating_point_v<T>,"NRCSM requires host scalar floating point");
  const T invalid=std::numeric_limits<T>::quiet_NaN();
  if (!std::isfinite(coefficient) || coefficient<T(0)) return {invalid,invalid,invalid};
  T scale=0;
  for (int k=0;k<9;++k) {
    if (!std::isfinite(gradient[k])) return {invalid,invalid,invalid};
    const T magnitude=std::abs(gradient[k]);
    if (magnitude>scale) scale=magnitude;
  }
  if (scale==T(0)) return {T(0),T(0),T(0)};
  T strainNorm=0,rotationNorm=0;
  for (int i=0;i<3;++i) for (int j=0;j<3;++j) {
    const T a=gradient[3*i+j]/scale,b=gradient[3*j+i]/scale;
    const T s=(a+b)/T(2),r=(a-b)/T(2);
    strainNorm+=s*s;rotationNorm+=r*r;
  }
  const T energy=strainNorm+rotationNorm;
  const T structure=(rotationNorm-strainNorm)/energy;
  const T f=std::abs(structure);
  const T amplitude=coefficient*f*std::sqrt(f);
  return {(amplitude*std::sqrt(T(2)*strainNorm))*scale,amplitude,structure};
}

template<typename GRADIENT,typename T>
T nrcsmViscosity(const GRADIENT& gradient,T coefficient=T(.05)) {
  return evaluateNrcsm(gradient,coefficient).viscosity;
}

} // namespace olb::sgs
#endif
