// SPDX-License-Identifier: GPL-2.0-or-later
/** Compile-time D3Q27 cumulant models and third-order regularization.
 * Formulations: Geier et al. (2015, 2017, 2021); Gehrke & Rung (2022).
 * No subgrid-scale model or parameter-selection algorithm is implied.
 */
#ifndef OLB_CUMULANT_MODELS_H
#define OLB_CUMULANT_MODELS_H

#include <type_traits>

namespace olb::cumulant {

/// Explicit historical replay, including the published collision's copy bug.
struct Legacy { };

enum class ThirdOrderPolicy { None, Soft, GR };

namespace regularization {
struct None {
  static constexpr auto policy = ThirdOrderPolicy::None;
};
struct Soft {
  static constexpr auto policy = ThirdOrderPolicy::Soft;
};
struct GR {
  static constexpr auto policy = ThirdOrderPolicy::GR;
};
} // namespace regularization

struct K15 {
  static constexpr auto thirdOrderPolicy = ThirdOrderPolicy::None;
  static constexpr bool advectionCorrection = false;
  static constexpr bool optimizedDiffusion = false;
  static constexpr bool limited = false;
  static constexpr const char* name = "K15";
};

struct K17 : K15 {
  static constexpr bool optimizedDiffusion = true;
  static constexpr const char* name = "K17";
};

struct KF3 : K17 {
  static constexpr bool advectionCorrection = true;
  static constexpr const char* name = "KF3";
};

/** Explicit policy composition for the optimized K17 and KF3 families.
 * K15 fixes all third-order rates to one and has no regularization parameter.
 * Invalid combinations are rejected when the type is instantiated.
 */
template <typename BASE, typename REGULARIZATION>
struct WithRegularization : BASE {
  static_assert(std::is_same_v<BASE,K17> || std::is_same_v<BASE,KF3>,
                "Regularization requires the K17 or KF3 base model");
  static_assert(std::is_same_v<REGULARIZATION,regularization::None>
             || std::is_same_v<REGULARIZATION,regularization::Soft>
             || std::is_same_v<REGULARIZATION,regularization::GR>,
                "Unsupported cumulant regularization policy");
  static constexpr auto thirdOrderPolicy = REGULARIZATION::policy;
  static constexpr bool limited = thirdOrderPolicy == ThirdOrderPolicy::Soft;
  static constexpr const char* name = [] {
    if constexpr (std::is_same_v<BASE,KF3>) {
      if constexpr (limited) return "KF3L";
      else if constexpr (thirdOrderPolicy == ThirdOrderPolicy::GR) return "KF3GR";
      else return "KF3";
    } else {
      if constexpr (limited) return "K17L";
      else if constexpr (thirdOrderPolicy == ThirdOrderPolicy::GR) return "K17GR";
      else return "K17";
    }
  }();
};

using K17L = WithRegularization<K17,regularization::Soft>;
using KF3L = WithRegularization<KF3,regularization::Soft>;
using K17GR = WithRegularization<K17,regularization::GR>;
using KF3GR = WithRegularization<KF3,regularization::GR>;

template <typename MODEL>
inline constexpr bool usesGR = MODEL::thirdOrderPolicy == ThirdOrderPolicy::GR;

template <typename MODEL>
inline constexpr bool supportedModel = std::is_same_v<MODEL,K15>
  || std::is_same_v<MODEL,K17> || std::is_same_v<MODEL,KF3>
  || std::is_same_v<MODEL,K17L> || std::is_same_v<MODEL,KF3L>
  || std::is_same_v<MODEL,K17GR> || std::is_same_v<MODEL,KF3GR>
  || std::is_same_v<MODEL,WithRegularization<K17,regularization::None>>
  || std::is_same_v<MODEL,WithRegularization<KF3,regularization::None>>;

} // namespace olb::cumulant
#endif
