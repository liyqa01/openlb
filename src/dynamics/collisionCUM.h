/*  This file is part of the OpenLB library
 *
 *  Copyright (C) 2022 Louis Kronberg, Pavel Eichler, Stephan Simonis
 *  E-mail contact: info@openlb.net
 *  The most recent release of OpenLB can be downloaded at
 *  <http://www.openlb.net/>
 *
 *  This program is free software; you can redistribute it and/or
 *  modify it under the terms of the GNU General Public License
 *  as published by the Free Software Foundation; either version 2
 *  of the License, or (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public
 *  License along with this program; if not, write to the Free
 *  Software Foundation, Inc., 51 Franklin Street, Fifth Floor,
 *  Boston, MA  02110-1301, USA.
*/


#ifndef DYNAMICS_COLLISION_CUM_H
#define DYNAMICS_COLLISION_CUM_H

#include "descriptor/definition/cum.h"
#include "collisionCUMLegacy.h"
#include "cumulantModels.h"
#include <limits>
#include <cmath>
#include <stdexcept>
#include <string>

namespace olb {

/// Compile-time model policies sharing the same D3Q27 kernel.
namespace cumulant {
template <typename T, typename MODEL, bool CONFIGURABLE_BULK>
class ParameterValidator;
/// Non-streaming, lattice-unit fields used only by KF3/KF3L.
struct ADVECTION_FLUX : descriptors::FIELD_BASE<3> { }; // (u Dxu,v Dyv,w Dzw)
struct ADVECTION_CORRECTION : descriptors::FIELD_BASE<3> { }; // diagonal divergence
// 0: unavailable, 1: fluid, 2: explicitly identified stationary halfway wall.
struct FD_DOMAIN : descriptors::FIELD_BASE<1> { };

template <typename V>
struct Coefficients {
  V omega3 = V(1), omega4 = V(1), omega5 = V(1);
  V A = V(0), B = V(0);
};
} // namespace cumulant

/** D3Q27 cumulant kernel, ported from module_collision.f90.
 *
 * Geier et al. (2015), doi:10.1016/j.camwa.2015.05.001;
 * Geier et al. (2017), doi:10.1016/j.jcp.2017.05.040;
 * Geier et al. (2021), doi:10.1007/s00162-020-00555-7.
 * K[a][b][c] uses explicit polynomial exponents, as in the Fortran source.
 * Populations are stored in OpenLB's shifted form f_i-w_i.
 */
template <typename DESCRIPTOR>
struct cum {
  static_assert(DESCRIPTOR::d == 3 && DESCRIPTOR::q == 27,
                "Cumulant Dynamics only implemented in D3Q27");
  static_assert(std::is_same_v<typename DESCRIPTOR::category_tag, descriptors::tag::CUM>,
                "DESCRIPTOR must be tagged as CUM");

  template <typename V> using Tensor = V[3][3][3];

  // Preserve the flat moment ordering exposed by the original Chimera helpers.
  static constexpr int momentIndices[27][3] = {
    {1,1,1}, {0,1,1}, {1,0,1}, {1,1,0}, {0,0,1}, {0,2,1}, {0,1,0},
    {0,1,2}, {1,0,0}, {1,0,2}, {0,0,0}, {0,0,2}, {0,2,0}, {0,2,2},
    {2,1,1}, {1,2,1}, {1,1,2}, {2,2,1}, {2,0,1}, {2,1,2}, {2,1,0},
    {1,2,2}, {1,2,0}, {2,2,2}, {2,2,0}, {2,0,2}, {2,0,0}
  };

  template <typename CELL, typename U, typename V = typename CELL::value_t>
  static void forwardFunctionToMoment(CELL& cell, const U& u, Tensor<V>& K) any_platform {
    Tensor<V> f, K2, K1;
    const V w[3] = {V(1)/V(6), V(2)/V(3), V(1)/V(6)};
    const V m[3] = {V(1), V(0), V(1)/V(3)};
    for (int q=0; q<27; ++q) {
      f[descriptors::c<DESCRIPTOR>(q,0)+1][descriptors::c<DESCRIPTOR>(q,1)+1]
       [descriptors::c<DESCRIPTOR>(q,2)+1] = cell[q];
    }
    for (int i=0; i<3; ++i) {
      for (int j=0; j<3; ++j) {
        K2[i][j][0] = (f[i][j][2] + f[i][j][0]) + f[i][j][1];
        K2[i][j][1] = (f[i][j][2] - f[i][j][0]) - u[2]*(K2[i][j][0] + w[i]*w[j]);
        K2[i][j][2] = (f[i][j][2] + f[i][j][0]) - V(2)*u[2]*(f[i][j][2] - f[i][j][0])
                       + u[2]*u[2]*(K2[i][j][0] + w[i]*w[j]);
      }
    }
    for (int i=0; i<3; ++i) {
      for (int j=0; j<3; ++j) {
        K1[i][0][j] = (K2[i][2][j] + K2[i][0][j]) + K2[i][1][j];
        K1[i][1][j] = (K2[i][2][j] - K2[i][0][j]) - u[1]*(K1[i][0][j] + w[i]*m[j]);
        K1[i][2][j] = (K2[i][2][j] + K2[i][0][j]) - V(2)*u[1]*(K2[i][2][j] - K2[i][0][j])
                       + u[1]*u[1]*(K1[i][0][j] + w[i]*m[j]);
      }
    }
    for (int i=0; i<3; ++i) {
      for (int j=0; j<3; ++j) {
        K[0][i][j] = (K1[2][i][j] + K1[0][i][j]) + K1[1][i][j];
        K[1][i][j] = (K1[2][i][j] - K1[0][i][j]) - u[0]*(K[0][i][j] + m[i]*m[j]);
        K[2][i][j] = (K1[2][i][j] + K1[0][i][j]) - V(2)*u[0]*(K1[2][i][j] - K1[0][i][j])
                      + u[0]*u[0]*(K[0][i][j] + m[i]*m[j]);
      }
    }
  }

  template <typename CELL, typename U, typename V = typename CELL::value_t>
  static void backwardMomentToFunction(CELL& cell, const U& u, const Tensor<V>& K) any_platform {
    Tensor<V> f, K2, K1;
    const V w[3] = {V(1)/V(6), V(2)/V(3), V(1)/V(6)};
    const V m[3] = {V(1), V(0), V(1)/V(3)};
    for (int i=0; i<3; ++i) {
      for (int j=0; j<3; ++j) {
        K1[1][i][j] = K[0][i][j]*(V(1)-u[0]*u[0]) - V(2)*u[0]*K[1][i][j]
                       - K[2][i][j] - m[i]*m[j]*u[0]*u[0];
        K1[0][i][j] = V(0.5)*((K[0][i][j]+m[i]*m[j])*(u[0]*u[0]-u[0])
                       + K[1][i][j]*(V(2)*u[0]-V(1)) + K[2][i][j]);
        K1[2][i][j] = V(0.5)*((K[0][i][j]+m[i]*m[j])*(u[0]*u[0]+u[0])
                       + K[1][i][j]*(V(2)*u[0]+V(1)) + K[2][i][j]);
      }
    }
    for (int i=0; i<3; ++i) {
      for (int j=0; j<3; ++j) {
        K2[i][1][j] = K1[i][0][j]*(V(1)-u[1]*u[1]) - V(2)*u[1]*K1[i][1][j]
                       - K1[i][2][j] - w[i]*m[j]*u[1]*u[1];
        K2[i][0][j] = V(0.5)*((K1[i][0][j]+w[i]*m[j])*(u[1]*u[1]-u[1])
                       + K1[i][1][j]*(V(2)*u[1]-V(1)) + K1[i][2][j]);
        K2[i][2][j] = V(0.5)*((K1[i][0][j]+w[i]*m[j])*(u[1]*u[1]+u[1])
                       + K1[i][1][j]*(V(2)*u[1]+V(1)) + K1[i][2][j]);
      }
    }
    for (int i=0; i<3; ++i) {
      for (int j=0; j<3; ++j) {
        f[i][j][1] = K2[i][j][0]*(V(1)-u[2]*u[2]) - V(2)*u[2]*K2[i][j][1]
                      - K2[i][j][2] - w[i]*w[j]*u[2]*u[2];
        f[i][j][0] = V(0.5)*((K2[i][j][0]+w[i]*w[j])*(u[2]*u[2]-u[2])
                      + K2[i][j][1]*(V(2)*u[2]-V(1)) + K2[i][j][2]);
        f[i][j][2] = V(0.5)*((K2[i][j][0]+w[i]*w[j])*(u[2]*u[2]+u[2])
                      + K2[i][j][1]*(V(2)*u[2]+V(1)) + K2[i][j][2]);
      }
    }
    for (int q=0; q<27; ++q) {
      cell[q] = f[descriptors::c<DESCRIPTOR>(q,0)+1][descriptors::c<DESCRIPTOR>(q,1)+1]
                 [descriptors::c<DESCRIPTOR>(q,2)+1];
    }
  }

  template <typename MOMENTA, typename CELL, typename U, typename V=typename CELL::value_t>
  static void computeMomenta(MOMENTA& moments, CELL& cell, U& u) any_platform {
    cumulant::legacy::Kernel<DESCRIPTOR>::computeMomenta(moments, cell, u);
  }
  template <typename MOMENTA, typename CELL, typename U, typename V=typename CELL::value_t>
  static void computePopulations(MOMENTA& moments, CELL& cell, U& u) any_platform {
    cumulant::legacy::Kernel<DESCRIPTOR>::computePopulations(moments, cell, u);
  }

  template <typename V>
  static cumulant::Coefficients<V> parameterizationDiffusion(V omg_1, V omg_2) any_platform {
    V omg_3, omg_4, omg_5, A, B;
    V sig_1, sig_2, sig_1_sqr, sig_2_sqr, sig_12, num_3, num_4, num_5, denom;
    sig_1 = ( V(2) - omg_1 ) / ( V(2) * omg_1 );
    sig_2 = ( V(2) - omg_2 ) / ( V(2) * omg_2 );
    sig_1_sqr = sig_1 * sig_1;
    sig_2_sqr = sig_2 * sig_2;
    sig_12 = sig_1 * sig_2;
    num_3 = V(8) * sig_1 * ( V(5) * sig_2 + sig_1 );
    num_4 = V(8) * sig_1 * ( sig_2 - V(7) * sig_1 );
    num_5 = V(24) * sig_1 * ( V(2) * sig_2_sqr + V(9) * sig_12 + sig_1_sqr );
    omg_3 = num_3 / ( V(2) * sig_2 + sig_1 + V(0.5) * num_3 );
    omg_4 = num_4 / ( V(2) * sig_2 - V(5) * sig_1 + V(0.5) * num_4 );
    omg_5 = num_5 / ( V(8) * sig_2_sqr + V(17) * sig_12 + V(2) * sig_1_sqr + V(0.5) * num_5 );
    denom = ( ( omg_1 - omg_2 ) / ( omg_1 * omg_2 ) ) * ( V(4) * sig_2 - sig_1 );
    A = - V(2) * ( sig_2_sqr - V(3) * sig_12 - sig_1_sqr ) / denom;
    B =   V(2) * ( sig_2_sqr + V(16) * sig_12 + sig_1_sqr ) / ( V(3) * denom );
    return {omg_3,omg_4,omg_5,A,B};
  }

  template <typename V>
  static void forwardMomentToCumulant(V drho, V rho, const Tensor<V>& K, Tensor<V>& C) any_platform {
    // Conserved entries are bookkeeping; collision only uses orders >=2.
    for(int a=0;a<3;++a) for(int b=0;b<3;++b) for(int c=0;c<3;++c) C[a][b][c]=K[a][b][c];
    C[1][1][0] = K[1][1][0];
    C[1][0][1] = K[1][0][1];
    C[0][1][1] = K[0][1][1];
    C[0][0][2] = K[0][0][2];
    C[0][2][0] = K[0][2][0];
    C[2][0][0] = K[2][0][0];
    C[1][2][0] = K[1][2][0];
    C[1][0][2] = K[1][0][2];
    C[0][1][2] = K[0][1][2];
    C[2][1][0] = K[2][1][0];
    C[2][0][1] = K[2][0][1];
    C[0][2][1] = K[0][2][1];
    C[1][1][1] = K[1][1][1];
    C[2][1][1] = K[2][1][1] - ( ( K[2][0][0] + V(1) / V(3) ) * K[0][1][1] + V(2) * K[1][1][0] * K[1][0][1] ) / rho;
    C[1][2][1] = K[1][2][1] - ( ( K[0][2][0] + V(1) / V(3) ) * K[1][0][1] + V(2) * K[1][1][0] * K[0][1][1] ) / rho;
    C[1][1][2] = K[1][1][2] - ( ( K[0][0][2] + V(1) / V(3) ) * K[1][1][0] + V(2) * K[1][0][1] * K[0][1][1] ) / rho;
    C[2][2][0] = K[2][2][0] - ( ( ( K[2][0][0] * K[0][2][0] + V(2) * K[1][1][0] * K[1][1][0] )  + ( K[2][0][0] +
      K[0][2][0] ) / V(3) ) / rho - ( drho / rho ) / V(9) );
    C[2][0][2] = K[2][0][2] - ( ( ( K[2][0][0] * K[0][0][2] + V(2) * K[1][0][1] * K[1][0][1] )  + ( K[2][0][0] +
      K[0][0][2] ) / V(3) ) / rho - ( drho / rho ) / V(9) );
    C[0][2][2] = K[0][2][2] - ( ( ( K[0][0][2] * K[0][2][0] + V(2) * K[0][1][1] * K[0][1][1] )  + ( K[0][0][2] +
      K[0][2][0] ) / V(3) ) / rho - ( drho / rho ) / V(9) );
    C[1][2][2] = K[1][2][2] - ( ( K[0][0][2] * K[1][2][0] + K[0][2][0] * K[1][0][2] + V(4) * K[0][1][1] * K[1][1][1]
      + V(2) * ( K[1][0][1] * K[0][2][1] + K[1][1][0] * K[0][1][2] ) ) + ( K[1][2][0] + K[1][0][2] ) / V(3) ) / rho;
    C[2][1][2] = K[2][1][2] - ( ( K[0][0][2] * K[2][1][0] + K[2][0][0] * K[0][1][2] + V(4) * K[1][0][1] * K[1][1][1]
      + V(2) * ( K[0][1][1] * K[2][0][1] + K[1][1][0] * K[1][0][2] ) ) + ( K[2][1][0] + K[0][1][2] ) / V(3) ) / rho;
    C[2][2][1] = K[2][2][1] - ( ( K[2][0][0] * K[0][2][1] + K[0][2][0] * K[2][0][1] + V(4) * K[1][1][0] * K[1][1][1]
      + V(2) * ( K[1][0][1] * K[1][2][0] + K[0][1][1] * K[2][1][0] ) ) + ( K[0][2][1] + K[2][0][1] ) / V(3) ) / rho;
    C[2][2][2] = K[2][2][2] - ( V(4) * K[1][1][1] * K[1][1][1] + K[2][0][0] * K[0][2][2] + K[0][2][0] * K[2][0][2] +
      K[0][0][2] * K[2][2][0]  + V(4) * ( K[0][1][1] * K[2][1][1] + K[1][0][1] * K[1][2][1] + K[1][1][0] * K[1][1][2]
      )  + V(2) * ( K[1][2][0] * K[1][0][2] + K[2][1][0] * K[0][1][2] + K[2][0][1] * K[0][2][1] ) ) / rho  + ( V(4) *
      ( K[1][0][1] * K[1][0][1] * K[0][2][0] + K[0][1][1] * K[0][1][1] * K[2][0][0] + K[1][1][0] * K[1][1][0] *
      K[0][0][2] )  + V(2) * K[2][0][0] * K[0][2][0] * K[0][0][2] + V(16) * K[1][1][0] * K[1][0][1] * K[0][1][1] ) / (
      rho * rho )  - ( V(3) * ( K[0][2][2] + K[2][0][2] + K[2][2][0] ) + ( K[2][0][0] + K[0][2][0] + K[0][0][2] ) ) /
      ( V(9) * rho )  + V(2) * ( V(2) * ( K[1][0][1] * K[1][0][1] + K[0][1][1] * K[0][1][1] + K[1][1][0] * K[1][1][0]
      )  + ( K[0][0][2] * K[0][2][0] + K[0][0][2] * K[2][0][0] + K[0][2][0] * K[2][0][0] )  + ( K[0][0][2] +
      K[0][2][0] + K[2][0][0] ) / V(3) ) / ( V(3) * rho * rho )  + ( drho * drho - drho ) / ( V(27) * rho * rho );
  }

  template <typename V>
  static void backwardCumulantToMoment(V drho, V rho, Tensor<V>& K, const Tensor<V>& C) any_platform {
    K[1][1][0] = C[1][1][0];
    K[1][0][1] = C[1][0][1];
    K[0][1][1] = C[0][1][1];
    K[0][0][2] = C[0][0][2];
    K[0][2][0] = C[0][2][0];
    K[2][0][0] = C[2][0][0];
    K[1][2][0] = C[1][2][0];
    K[1][0][2] = C[1][0][2];
    K[0][1][2] = C[0][1][2];
    K[2][1][0] = C[2][1][0];
    K[2][0][1] = C[2][0][1];
    K[0][2][1] = C[0][2][1];
    K[1][1][1] = C[1][1][1];
    K[2][1][1] = C[2][1][1] + ( ( K[2][0][0] + V(1) / V(3) ) * K[0][1][1] + V(2) * K[1][1][0] * K[1][0][1] ) / rho;
    K[1][2][1] = C[1][2][1] + ( ( K[0][2][0] + V(1) / V(3) ) * K[1][0][1] + V(2) * K[1][1][0] * K[0][1][1] ) / rho;
    K[1][1][2] = C[1][1][2] + ( ( K[0][0][2] + V(1) / V(3) ) * K[1][1][0] + V(2) * K[1][0][1] * K[0][1][1] ) / rho;
    K[2][2][0] = C[2][2][0] + ( ( ( K[2][0][0] * K[0][2][0] + V(2) * K[1][1][0] * K[1][1][0] )  + ( K[2][0][0] +
      K[0][2][0] ) / V(3) ) / rho - ( drho / rho ) / V(9) );
    K[2][0][2] = C[2][0][2] + ( ( ( K[2][0][0] * K[0][0][2] + V(2) * K[1][0][1] * K[1][0][1] )  + ( K[2][0][0] +
      K[0][0][2] ) / V(3) ) / rho - ( drho / rho ) / V(9) );
    K[0][2][2] = C[0][2][2] + ( ( ( K[0][0][2] * K[0][2][0] + V(2) * K[0][1][1] * K[0][1][1] )  + ( K[0][0][2] +
      K[0][2][0] ) / V(3) ) / rho - ( drho / rho ) / V(9) );
    K[1][2][2] = C[1][2][2] + ( ( K[0][0][2] * K[1][2][0] + K[0][2][0] * K[1][0][2] + V(4) * K[0][1][1] * K[1][1][1]
      + V(2) * ( K[1][0][1] * K[0][2][1] + K[1][1][0] * K[0][1][2] ) ) + ( K[1][2][0] + K[1][0][2] ) / V(3) ) / rho;
    K[2][1][2] = C[2][1][2] + ( ( K[0][0][2] * K[2][1][0] + K[2][0][0] * K[0][1][2] + V(4) * K[1][0][1] * K[1][1][1]
      + V(2) * ( K[0][1][1] * K[2][0][1] + K[1][1][0] * K[1][0][2] ) ) + ( K[2][1][0] + K[0][1][2] ) / V(3) ) / rho;
    K[2][2][1] = C[2][2][1] + ( ( K[2][0][0] * K[0][2][1] + K[0][2][0] * K[2][0][1] + V(4) * K[1][1][0] * K[1][1][1]
      + V(2) * ( K[1][0][1] * K[1][2][0] + K[0][1][1] * K[2][1][0] ) ) + ( K[0][2][1] + K[2][0][1] ) / V(3) ) / rho;
    K[2][2][2] = C[2][2][2] + ( V(4) * K[1][1][1] * K[1][1][1] + K[2][0][0] * K[0][2][2] + K[0][2][0] * K[2][0][2] +
      K[0][0][2] * K[2][2][0]  + V(4) * ( K[0][1][1] * K[2][1][1] + K[1][0][1] * K[1][2][1] + K[1][1][0] * K[1][1][2]
      )  + V(2) * ( K[1][2][0] * K[1][0][2] + K[2][1][0] * K[0][1][2] + K[2][0][1] * K[0][2][1] ) ) / rho  - ( V(4) *
      ( K[1][0][1] * K[1][0][1] * K[0][2][0] + K[0][1][1] * K[0][1][1] * K[2][0][0] + K[1][1][0] * K[1][1][0] *
      K[0][0][2] )  + V(2) * K[2][0][0] * K[0][2][0] * K[0][0][2] + V(16) * K[1][1][0] * K[1][0][1] * K[0][1][1] ) / (
      rho * rho )  + ( V(3) * ( K[0][2][2] + K[2][0][2] + K[2][2][0] ) + ( K[2][0][0] + K[0][2][0] + K[0][0][2] ) ) /
      ( V(9) * rho )  - V(2) * ( V(2) * ( K[1][0][1] * K[1][0][1] + K[0][1][1] * K[0][1][1] + K[1][1][0] * K[1][1][0]
      )  + ( K[0][0][2] * K[0][2][0] + K[0][0][2] * K[2][0][0] + K[0][2][0] * K[2][0][0] )  + ( K[0][0][2] +
      K[0][2][0] + K[2][0][0] ) / V(3) ) / ( V(3) * rho * rho )  - ( drho * drho - drho ) / ( V(27) * rho * rho );
  }

  template <typename V>
  static void computeDiagonalGradients(V rho, V omega1, V omega2, const Tensor<V>& K, const Tensor<V>& C, V* grad) any_platform {
    const V shear=V(0.5)*omega1/rho;
    const V bulk=V(0.5)*omega2/rho*(C[2][0][0]+C[0][2][0]+C[0][0][2]-K[0][0][0]);
    // Evaluate each diagonal directly: do not obtain a tiny gy/gz by cancelling
    // an already rounded gx against a second, large normal-mode contribution.
    grad[0]=-shear*(V(2)*C[2][0][0]-C[0][2][0]-C[0][0][2])-bulk;
    grad[1]=-shear*(V(2)*C[0][2][0]-C[2][0][0]-C[0][0][2])-bulk;
    grad[2]=-shear*(V(2)*C[0][0][2]-C[2][0][0]-C[0][2][0])-bulk;
  }

  template <typename V>
  static void computeVelocityGradients(V rho, V omega1, V omega2, const Tensor<V>& K, const Tensor<V>& C, V (&grad)[6]) any_platform {
    computeDiagonalGradients(rho,omega1,omega2,K,C,grad);
    grad[3] = - V(3) * omega1 / rho * C[1][1][0];
    grad[4] = - V(3) * omega1 / rho * C[1][0][1];
    grad[5] = - V(3) * omega1 / rho * C[0][1][1];
  }

  /// Restrict the same conditioned tensor transform to 000, 200, 020 and 002.
  /// Operation order of every retained entry equals forwardFunctionToMoment.
  /// Other entries of K are deliberately unspecified and are never read by q.
  template <typename CELL, typename U, typename V=typename CELL::value_t>
  static void forwardDiagonalMoments(CELL& cell, const U& u, Tensor<V>& K) any_platform {
    Tensor<V> f;
    V z0[3][3],z2[3][3],y0[3],y2[3],yz2[3];
    const V w[3]={V(1)/V(6),V(2)/V(3),V(1)/V(6)};
    for (int q=0; q<27; ++q) {
      f[descriptors::c<DESCRIPTOR>(q,0)+1][descriptors::c<DESCRIPTOR>(q,1)+1]
       [descriptors::c<DESCRIPTOR>(q,2)+1]=cell[q];
    }
    for (int i=0; i<3; ++i) {
      for (int j=0; j<3; ++j) {
        z0[i][j]=(f[i][j][2]+f[i][j][0])+f[i][j][1];
        z2[i][j]=(f[i][j][2]+f[i][j][0])-V(2)*u[2]*(f[i][j][2]-f[i][j][0])
          +u[2]*u[2]*(z0[i][j]+w[i]*w[j]);
      }
      y0[i]=(z0[i][2]+z0[i][0])+z0[i][1];
      y2[i]=(z0[i][2]+z0[i][0])-V(2)*u[1]*(z0[i][2]-z0[i][0])
        +u[1]*u[1]*(y0[i]+w[i]);
      yz2[i]=(z2[i][2]+z2[i][0])+z2[i][1];
    }
    K[0][0][0]=(y0[2]+y0[0])+y0[1];
    K[2][0][0]=(y0[2]+y0[0])-V(2)*u[0]*(y0[2]-y0[0])
      +u[0]*u[0]*(K[0][0][0]+V(1));
    K[0][2][0]=(y2[2]+y2[0])+y2[1];
    K[0][0][2]=(yz2[2]+yz2[0])+yz2[1];
  }

  template <typename CELL, typename U, typename V=typename CELL::value_t>
  static void computeAdvectionFlux(CELL& cell, V rho, const U& u,
                                   V omega1, V omega2, V (&flux)[3]) any_platform {
    Tensor<V> K;
    forwardDiagonalMoments(cell,u,K);
    V grad[3];
    // Second cumulants equal second central moments in this representation.
    computeDiagonalGradients(rho,omega1,omega2,K,K,grad);
    for (int d=0; d<3; ++d) flux[d]=u[d]*grad[d];
  }

  /// Explicit third-order rate policy. New policies currently target CPU scalar storage.
  template <typename MODEL, typename V>
  static V thirdOrderRate(V value, V rate, V rho, V limit, V gr=V(0)) any_platform {
    const V magnitude=util::fabs(value);
    if constexpr (MODEL::thirdOrderPolicy==cumulant::ThirdOrderPolicy::Soft) {
      return rate+(V(1)-rate)*magnitude/(rho*limit+magnitude);
    } else if constexpr (cumulant::usesGR<MODEL>) {
      static_assert(std::is_floating_point_v<V>, "Gehrke and Rung (2022) policies require CPU scalar floating point");
      if (!std::isfinite(value) || !std::isfinite(gr) || gr<V(0)
          || !std::isfinite(rate) || !(rate>V(0) && rate<V(2))
          || !std::isfinite(rho) || !(rho>V(0))) {
        throw std::domain_error(std::string(MODEL::name)+": non-finite/invalid C, rho, base rate or C_omega; C="
          +std::to_string(value)+", rho="+std::to_string(rho)+", rate="+std::to_string(rate)+", C_omega="+std::to_string(gr));
      }
      V effective=rate;
      effective=rate*(V(1)+gr*magnitude); // raw, density-scaled C, not |C|/rho
      if (!std::isfinite(effective) || !(effective>V(0) && effective<V(2))) {
        throw std::domain_error(std::string(MODEL::name)+": computed third-order rate outside (0,2); no clipping; base="
          +std::to_string(rate)+", C="+std::to_string(value)+", C_omega="+std::to_string(gr));
      }
      return effective;
    } else {
      return rate;
    }
  }

  template <typename MODEL, typename V>
  static V relaxThirdOrder(V value, V rate, V rho, V limit, V gr=V(0)) any_platform {
    if constexpr (cumulant::usesGR<MODEL>) {
      const V effective=thirdOrderRate<MODEL>(value,rate,rho,limit,gr);
      return (V(1)-effective)*value;
    } else if constexpr (MODEL::limited) {
      const V magnitude = util::fabs(value);
      const V scale=rho*limit;
      const V denominator=scale+magnitude;
      // (1-effective)*value = (1-rate)*value*scale/(scale+|value|).
      // Divide the larger operand first to retain tiny limited residuals.
      if (magnitude<=scale) {
        return ((V(1)-rate)*value)*(scale/denominator);
      }
      return ((V(1)-rate)*scale)*(value/denominator);
    } else {
      return (V(1)-rate)*value;
    }
  }

  template <typename MODEL, typename V, typename U>
  static void collisionCumulant(V rho, const U& u, V omega1, V omega2,
                               const cumulant::Coefficients<V>& coeff, const V (&limiter)[3],
                               const Tensor<V>& K, Tensor<V>& C,
                               const V* advection=nullptr, V gr=V(0)) any_platform {
    V grad[6], a1, a2, a3;
    computeVelocityGradients(rho,omega1,omega2,K,C,grad);
    C[1][1][0] = ( V(1) - omega1 ) * C[1][1][0];
    C[1][0][1] = ( V(1) - omega1 ) * C[1][0][1];
    C[0][1][1] = ( V(1) - omega1 ) * C[0][1][1];
    a1 = ( V(1) - omega1 ) * ( C[2][0][0] - C[0][2][0]            );
    a2 = ( V(1) - omega1 ) * ( C[2][0][0]            - C[0][0][2] );
    a3 = ( V(1) - omega2 ) * ( C[2][0][0] + C[0][2][0] + C[0][0][2] ) + K[0][0][0] * omega2;
    a1 = a1 - V(3) * rho * ( V(1) - V(0.5) * omega1 ) * ( u[0] * u[0] * grad[0] - u[1] * u[1] * grad[1]                     );
    a2 = a2 - V(3) * rho * ( V(1) - V(0.5) * omega1 ) * ( u[0] * u[0] * grad[0]                     - u[2] * u[2] * grad[2] );
    a3 = a3 - V(3) * rho * ( V(1) - V(0.5) * omega2 ) * ( u[0] * u[0] * grad[0] + u[1] * u[1] * grad[1] + u[2] * u[2] * grad[2] );
    if constexpr (MODEL::advectionCorrection) {
      // Geier et al. (2021), A.43--A.45. H is evaluated at this same time level.
      const V sigma=(V(2)-omega1)/(V(2)*omega1);
      const V shear=rho*omega1*(V(2)*sigma*sigma-V(1)/V(6));
      const V bulk=rho*(V(6)-V(3)*(omega1+omega2)+omega1*omega2)/(V(3)*omega1);
      a1 += shear*(advection[0]-advection[1]);
      a2 += shear*(advection[0]-advection[2]);
      a3 += bulk*(advection[0]+advection[1]+advection[2]);
    }
    C[2][0][0] = ( a1 + a2 + a3 ) / V(3);
    C[0][2][0] = C[2][0][0] - a1;
    C[0][0][2] = C[2][0][0] - a2;

    // Third-order sums, differences and C111 have distinct rates (2017).
    a1 = relaxThirdOrder<MODEL>(C[1][2][0]+C[1][0][2],coeff.omega3,rho,limiter[0],gr);
    a2 = relaxThirdOrder<MODEL>(C[1][2][0]-C[1][0][2],coeff.omega4,rho,limiter[1],gr);
    C[1][2][0] = V(0.5)*(a1+a2); C[1][0][2] = V(0.5)*(a1-a2);
    a1 = relaxThirdOrder<MODEL>(C[2][1][0]+C[0][1][2],coeff.omega3,rho,limiter[0],gr);
    a2 = relaxThirdOrder<MODEL>(C[2][1][0]-C[0][1][2],coeff.omega4,rho,limiter[1],gr);
    C[2][1][0] = V(0.5)*(a1+a2); C[0][1][2] = V(0.5)*(a1-a2);
    a1 = relaxThirdOrder<MODEL>(C[2][0][1]+C[0][2][1],coeff.omega3,rho,limiter[0],gr);
    a2 = relaxThirdOrder<MODEL>(C[2][0][1]-C[0][2][1],coeff.omega4,rho,limiter[1],gr);
    C[2][0][1] = V(0.5)*(a1+a2); C[0][2][1] = V(0.5)*(a1-a2);
    C[1][1][1] = relaxThirdOrder<MODEL>(C[1][1][1],coeff.omega5,rho,limiter[2],gr);

    // All selected models use omega6..omega10 = 1.
    if constexpr (MODEL::optimizedDiffusion) {
      const V sigma = (V(2)-omega1)/(V(2)*omega1);
      // Algebraic inversion of the two normal modes and their trace (rates=1).
      // The absent axis cancels exactly before floating-point evaluation.
      const V fourth=-V(2)*sigma*coeff.A*rho/V(3);
      C[2][2][0]=fourth*(grad[0]+grad[1]);
      C[2][0][2]=fourth*(grad[0]+grad[2]);
      C[0][2][2]=fourth*(grad[1]+grad[2]);
      C[2][1][1] = -sigma*coeff.B*rho*grad[5]/V(3);
      C[1][2][1] = -sigma*coeff.B*rho*grad[4]/V(3);
      C[1][1][2] = -sigma*coeff.B*rho*grad[3]/V(3);
    } else {
      C[2][2][0]=C[2][0][2]=C[0][2][2]=V(0);
      C[2][1][1]=C[1][2][1]=C[1][1][2]=V(0);
    }
    C[2][2][1]=C[2][1][2]=C[1][2][2]=C[2][2][2]=V(0);
  }

  template <typename MODEL, typename CELL, typename U, typename V=typename CELL::value_t>
  static V collide(CELL& cell, V omega1, V omega2, V rho, const U& u, const V (&limiter)[3], V gr=V(0)) any_platform {
    Tensor<V> K, C;
    forwardFunctionToMoment(cell,u,K);
    forwardMomentToCumulant(rho-V(1),rho,K,C);
    cumulant::Coefficients<V> coeff;
    if constexpr (MODEL::optimizedDiffusion) coeff=parameterizationDiffusion(omega1,omega2);
    if constexpr (MODEL::advectionCorrection) {
      const auto field=cell.template getField<cumulant::ADVECTION_CORRECTION>();
      const V advection[3]={field[0],field[1],field[2]};
      collisionCumulant<MODEL>(rho,u,omega1,omega2,coeff,limiter,K,C,advection,gr);
    } else {
      collisionCumulant<MODEL>(rho,u,omega1,omega2,coeff,limiter,K,C,static_cast<const V*>(nullptr),gr);
    }
    backwardCumulantToMoment(rho-V(1),rho,K,C);
    // Force-centered momenta supply u=j/rho+g/2. No additional Guo forcing.
    K[1][0][0]=-K[1][0][0]; K[0][1][0]=-K[0][1][0]; K[0][0][1]=-K[0][0][1];
    backwardMomentToFunction(cell,u,K);
    return util::normSqr<V,3>(u);
  }

  // Explicit replay of the published pre-extension numerical operator.
  template <typename CELL, typename U, typename V=typename CELL::value_t>
  static V legacyCollision(CELL& cell, const V& omega, V& rho, U& u) any_platform {
    return cumulant::legacy::Kernel<DESCRIPTOR>::cumCollision(cell,omega,rho,u);
  }

  // Keep the direct development API: verified K15, with optional explicit bulk.
  template <typename CELL, typename U, typename V=typename CELL::value_t>
  static V cumCollision(CELL& cell, const V& omega, V& rho, U& u,
                        const V& omega2=V(1)) any_platform {
    const V limiter[3]={V(0),V(0),V(0)};
    return collide<cumulant::K15>(cell,omega,omega2,rho,u,limiter);
  }
};

namespace collision {

// Retained from the existing devel implementation. Explicitly set when used.
struct CUM_BULK_OMEGA : public descriptors::FIELD_BASE<1> {
  static constexpr bool isCumulantParameter = true;
  template <typename T, typename DESCRIPTOR>
  static constexpr auto getInitialValue() { return FieldD<T,DESCRIPTOR,CUM_BULK_OMEGA>(T(1)); }
  template <typename T, typename DESCRIPTOR, typename FIELD>
  static constexpr auto isValid(FieldD<T,DESCRIPTOR,FIELD> value) { return value[0]>T(0) && value[0]<T(2); }
};

/// Positive lambda3, lambda4, lambda5; required by K17L and KF3L.
struct CUM_LIMITER : public descriptors::FIELD_BASE<3> {
  static constexpr bool isCumulantParameter = true;
  template <typename T, typename DESCRIPTOR, typename FIELD>
  static constexpr auto isValid(FieldD<T,DESCRIPTOR,FIELD> value) {
    return value[0]>T(0) && value[0]<=std::numeric_limits<T>::max()
        && value[1]>T(0) && value[1]<=std::numeric_limits<T>::max()
        && value[2]>T(0) && value[2]<=std::numeric_limits<T>::max();
  }
};

/// Fixed coefficient Re_Delta/(10 Ma); raw-C GR policies only.
struct CUM_GR_COEFFICIENT : public descriptors::FIELD_BASE<1> {
  static constexpr bool isCumulantParameter = true;
  template <typename T, typename DESCRIPTOR, typename FIELD>
  static constexpr auto isValid(FieldD<T,DESCRIPTOR,FIELD> value) {
    return value[0]>=T(0) && value[0]<=std::numeric_limits<T>::max();
  }
};

/// The standard CUM collision; model and bulk-parameter access are compile-time.
struct CUM {
  template <typename MODEL, bool CONFIGURABLE_BULK=false>
  struct WithModel {
    static_assert(cumulant::supportedModel<MODEL>, "Unsupported cumulant model");
    using BulkParameters=std::conditional_t<CONFIGURABLE_BULK,
        meta::list<descriptors::OMEGA,CUM_BULK_OMEGA>,meta::list<descriptors::OMEGA>>;
    using ModelParameters=std::conditional_t<MODEL::limited,
        typename BulkParameters::template append<CUM_LIMITER>,BulkParameters>;
    using parameters=std::conditional_t<cumulant::usesGR<MODEL>,
        typename ModelParameters::template append<CUM_GR_COEFFICIENT>,ModelParameters>;
    static std::string getName() {
      return std::string("CUM/")+MODEL::name+(CONFIGURABLE_BULK ? "/bulk" : "");
    }
    template <typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
    struct type {
      static constexpr bool advectionCorrection = MODEL::advectionCorrection;
      // Numeric dummy field probes have zero rates. State-domain errors may be
      // ignored there after all accessed fields were fetched, never in a solver.
      static constexpr bool hasStateDomainChecks = cumulant::usesGR<MODEL>;
      template <typename T>
      using ParameterValidation=cumulant::ParameterValidator<T,MODEL,CONFIGURABLE_BULK>;
      using MomentaF=typename MOMENTA::template type<DESCRIPTOR>;
      using EquilibriumF=typename EQUILIBRIUM::template type<DESCRIPTOR,MOMENTA>;
      template <typename CELL, typename PARAMETERS, typename V=typename CELL::value_t>
      CellStatistic<V> apply(CELL& cell, PARAMETERS& params) any_platform {
        const V omega=params.template get<descriptors::OMEGA>();
        V omega2=V(1), limiter[3]={V(0),V(0),V(0)};
        if constexpr (CONFIGURABLE_BULK) omega2=params.template get<CUM_BULK_OMEGA>();
        if constexpr (MODEL::limited) {
          const auto lambda=params.template get<CUM_LIMITER>();
          for (int i=0;i<3;++i) limiter[i]=lambda[i];
        }
        V rho,u[DESCRIPTOR::d];
        MomentaF().computeRhoU(cell,rho,u);
        V gr=V(0);
        if constexpr (cumulant::usesGR<MODEL>) gr=params.template get<CUM_GR_COEFFICIENT>();
        const V uSqr=cum<DESCRIPTOR>::template collide<MODEL>(cell,omega,omega2,rho,u,limiter,gr);
        return {rho,uSqr};
      }
    };
  };
  using parameters=typename WithModel<cumulant::K15>::parameters;
  template <typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
  using type=typename WithModel<cumulant::K15>::template type<DESCRIPTOR,MOMENTA,EQUILIBRIUM>;
  static std::string getName() { return "CUM"; }
};

/// Replay only: the unmodified published collision does not relax its modes.
struct LegacyCUM {
  // Archived numerical behavior, including its structured-binding copy bug.
  using parameters = meta::list<descriptors::OMEGA>;
  template <typename DESCRIPTOR, typename MOMENTA, typename EQUILIBRIUM>
  struct type {
    static constexpr bool advectionCorrection = false;
    using MomentaF = typename MOMENTA::template type<DESCRIPTOR>;
    using EquilibriumF = typename EQUILIBRIUM::template type<DESCRIPTOR,MOMENTA>;
    template <typename CELL, typename PARAMETERS, typename V=typename CELL::value_t>
    CellStatistic<V> apply(CELL& cell, PARAMETERS& parameters) any_platform {
      // Concept probes use a D2Q9 placeholder without executing this body.
      static_assert(DESCRIPTOR::d == 3 && DESCRIPTOR::q == 27,
                    "Cumulant Dynamics only implemented in D3Q27");
      const V omega = parameters.template get<descriptors::OMEGA>();
      V rho, u[DESCRIPTOR::d];
      MomentaF().computeRhoU(cell, rho, u);
      return {rho, cumulant::legacy::Kernel<DESCRIPTOR>::cumCollision(cell, omega, rho, u)};
    }
  };
  static std::string getName() { return "LegacyCUM"; }
};

// Compatibility alias for the existing devel API, sharing the same kernel.
using CUMWithBulk=CUM::WithModel<cumulant::K15,true>;

} // namespace collision
} // namespace olb
#include "cumulantParameters.h"
#endif
