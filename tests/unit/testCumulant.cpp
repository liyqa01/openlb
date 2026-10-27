/*  This file is part of the OpenLB library
*
*  Copyright (C) 2026 Xuchang Yuan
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

#include <gtest/gtest.h>
#include "helper/framework.h"

#include <olb.h>

#include <cmath>

using namespace olb;

using T = double;
using DESCRIPTOR = descriptors::D3Q27<descriptors::tag::CUM>;

::testing::Environment* const olbEnvironment =
  ::testing::AddGlobalTestEnvironment(new OlbInitTestEnvironment);

namespace {

constexpr int q = DESCRIPTOR::q;

/// Populations as stored by OpenLB, i.e. without the lattice weights
struct Populations {
  using value_t = T;

  T f[q] { };

  T& operator[](int iPop) {
    return f[iPop];
  }
  T operator[](int iPop) const {
    return f[iPop];
  }
};

/// Exponents of the central moments in the order used by cum::computeMomenta
/// (a, b, c denote the exponents 0, 1, 2, see the structured binding in cum::cumCollision)
constexpr const char* momentOrder[q] = {
  "bbb", "abb", "bab", "bba", "aab", "acb", "aba", "abc", "baa", "bac", "aaa",
  "aac", "aca", "acc", "cbb", "bcb", "bbc", "ccb", "cab", "cbc", "cba", "bcc",
  "bca", "ccc", "cca", "cac", "caa"
};

/// sum_i f_i prod_d (c_id - u_d)^e_d of the populations including the lattice weights
T centralMoment(const Populations& f, const T u[3], int ex, int ey, int ez)
{
  const int e[3] {ex, ey, ez};
  T moment { };
  for (int iPop=0; iPop < q; ++iPop) {
    T product = f[iPop] + descriptors::t<T,DESCRIPTOR>(iPop);
    for (int iD=0; iD < 3; ++iD) {
      product *= std::pow(descriptors::c<DESCRIPTOR>(iPop,iD) - u[iD], e[iD]);
    }
    moment += product;
  }
  return moment;
}

/// sum_i t_i prod_d c_id^e_d, the part removed by the well conditioned transformation
T weightMoment(int ex, int ey, int ez)
{
  const int e[3] {ex, ey, ez};
  T moment { };
  for (int iPop=0; iPop < q; ++iPop) {
    T product = descriptors::t<T,DESCRIPTOR>(iPop);
    for (int iD=0; iD < 3; ++iD) {
      product *= std::pow(T(descriptors::c<DESCRIPTOR>(iPop,iD)), e[iD]);
    }
    moment += product;
  }
  return moment;
}

/// Perturbed second order equilibrium with u_x != 0
Populations makePopulations()
{
  const T rho = 1.02;
  const T u[3] {0.05, -0.03, 0.02};
  const T uSqr = u[0]*u[0] + u[1]*u[1] + u[2]*u[2];
  Populations f;
  for (int iPop=0; iPop < q; ++iPop) {
    T cu { };
    for (int iD=0; iD < 3; ++iD) {
      cu += descriptors::c<DESCRIPTOR>(iPop,iD) * u[iD];
    }
    const T fEq = descriptors::t<T,DESCRIPTOR>(iPop) * rho * (1 + 3*cu + 4.5*cu*cu - 1.5*uSqr);
    f[iPop] = fEq * (1 + 0.01*std::sin(iPop + 1)) - descriptors::t<T,DESCRIPTOR>(iPop);
  }
  return f;
}

void computeRhoU(const Populations& f, T& rho, T u[3])
{
  const T zero[3] { };
  rho = centralMoment(f, zero, 0, 0, 0);
  u[0] = centralMoment(f, zero, 1, 0, 0) / rho;
  u[1] = centralMoment(f, zero, 0, 1, 0) / rho;
  u[2] = centralMoment(f, zero, 0, 0, 1) / rho;
}

}

TEST(cumulant, forwardChimeraTransformation)
{
  Populations f = makePopulations();
  T rho, u[3];
  computeRhoU(f, rho, u);
  ASSERT_GT(std::abs(u[0]), 0.01);

  T moments[q];
  cum<DESCRIPTOR>::computeMomenta(moments, f, u);

  for (int i=0; i < q; ++i) {
    const int ex = momentOrder[i][0] - 'a';
    const int ey = momentOrder[i][1] - 'a';
    const int ez = momentOrder[i][2] - 'a';
    EXPECT_NEAR(moments[i], centralMoment(f, u, ex, ey, ez) - weightMoment(ex, ey, ez), 1e-14)
      << "central moment m" << momentOrder[i];
  }
}

TEST(cumulant, collisionStep)
{
  const T omega = 1.6;
  ConcreteBlockLattice<T,DESCRIPTOR> lattice(Vector<int,3>{1, 1, 1});
  lattice.defineDynamics<CUMdynamics>({0, 0, 0});
  lattice.setParameter<descriptors::OMEGA>(omega);
  lattice.initialize();

  const Populations f = makePopulations();
  T rho, u[3];
  computeRhoU(f, rho, u);
  {
    auto cell = lattice.get(0, 0, 0);
    for (int iPop=0; iPop < q; ++iPop) {
      cell[iPop] = f[iPop];
    }
  }

  lattice.collide();

  Populations fPost;
  {
    auto cell = lattice.get(0, 0, 0);
    for (int iPop=0; iPop < q; ++iPop) {
      fPost[iPop] = cell[iPop];
    }
  }
  auto pre = [&](int ex, int ey, int ez) {
    return centralMoment(f, u, ex, ey, ez);
  };
  auto post = [&](int ex, int ey, int ez) {
    return centralMoment(fPost, u, ex, ey, ez);
  };
  const T eps = 1e-13;

  // Conserved moments
  T rhoPost, uPost[3];
  computeRhoU(fPost, rhoPost, uPost);
  EXPECT_NEAR(rhoPost, rho, eps);
  for (int iD=0; iD < 3; ++iD) {
    EXPECT_NEAR(uPost[iD], u[iD], eps);
  }

  // Second order: shear and normal stress differences relax with omega, the trace to equilibrium
  EXPECT_NEAR(post(1,1,0), (1 - omega) * pre(1,1,0), eps);
  EXPECT_NEAR(post(1,0,1), (1 - omega) * pre(1,0,1), eps);
  EXPECT_NEAR(post(0,1,1), (1 - omega) * pre(0,1,1), eps);
  EXPECT_NEAR(post(2,0,0) - post(0,2,0), (1 - omega) * (pre(2,0,0) - pre(0,2,0)), eps);
  EXPECT_NEAR(post(2,0,0) - post(0,0,2), (1 - omega) * (pre(2,0,0) - pre(0,0,2)), eps);
  EXPECT_NEAR(post(2,0,0) + post(0,2,0) + post(0,0,2), rho, eps);

  // Third order central moments are relaxed to zero
  EXPECT_NEAR(post(1,1,1), 0, eps);
  EXPECT_NEAR(post(2,1,0), 0, eps);
  EXPECT_NEAR(post(2,0,1), 0, eps);
  EXPECT_NEAR(post(1,2,0), 0, eps);
  EXPECT_NEAR(post(0,2,1), 0, eps);
  EXPECT_NEAR(post(1,0,2), 0, eps);
  EXPECT_NEAR(post(0,1,2), 0, eps);

  // Fourth and sixth order cumulants are relaxed to zero, Geier et al. (2015) Eqs. (81), (82), (84)
  const T k110 = post(1,1,0), k101 = post(1,0,1), k011 = post(0,1,1);
  const T k200 = post(2,0,0), k020 = post(0,2,0), k002 = post(0,0,2);
  EXPECT_NEAR(post(2,1,1), (k200*k011 + 2*k110*k101) / rho, eps);
  EXPECT_NEAR(post(1,2,1), (k020*k101 + 2*k110*k011) / rho, eps);
  EXPECT_NEAR(post(1,1,2), (k002*k110 + 2*k101*k011) / rho, eps);
  EXPECT_NEAR(post(2,2,0), (k200*k020 + 2*k110*k110) / rho, eps);
  EXPECT_NEAR(post(2,0,2), (k200*k002 + 2*k101*k101) / rho, eps);
  EXPECT_NEAR(post(0,2,2), (k020*k002 + 2*k011*k011) / rho, eps);

  const T k111 = post(1,1,1);
  const T k022 = post(0,2,2), k202 = post(2,0,2), k220 = post(2,2,0);
  const T k211 = post(2,1,1), k121 = post(1,2,1), k112 = post(1,1,2);
  const T k120 = post(1,2,0), k102 = post(1,0,2), k210 = post(2,1,0);
  const T k012 = post(0,1,2), k201 = post(2,0,1), k021 = post(0,2,1);
  const T k222 = (4*k111*k111 + k200*k022 + k020*k202 + k002*k220
                  + 4*(k011*k211 + k101*k121 + k110*k112)
                  + 2*(k120*k102 + k210*k012 + k201*k021)) / rho
               - (16*k110*k101*k011 + 4*(k101*k101*k020 + k011*k011*k200 + k110*k110*k002)
                  + 2*k200*k020*k002) / (rho*rho);
  EXPECT_NEAR(post(2,2,2), k222, eps);
}
