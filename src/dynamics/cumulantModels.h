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

/** Explicit policy composition for the optimized K17 family.
 * K15 fixes all third-order rates to one and has no regularization parameter.
 * Invalid combinations are rejected when the type is instantiated.
 */
template <typename BASE, typename REGULARIZATION>
struct WithRegularization : BASE {
  static_assert(std::is_same_v<BASE,K17>,
                "Regularization requires the K17 base model");
  static_assert(std::is_same_v<REGULARIZATION,regularization::None>
             || std::is_same_v<REGULARIZATION,regularization::Soft>
             || std::is_same_v<REGULARIZATION,regularization::GR>,
                "Unsupported cumulant regularization policy");
  static constexpr auto thirdOrderPolicy = REGULARIZATION::policy;
  static constexpr bool limited = thirdOrderPolicy == ThirdOrderPolicy::Soft;
  static constexpr const char* name = [] {
    if constexpr (limited) return "K17L";
    else if constexpr (thirdOrderPolicy == ThirdOrderPolicy::GR) return "K17GR";
    else return "K17";
  }();
};

using K17L = WithRegularization<K17,regularization::Soft>;
using K17GR = WithRegularization<K17,regularization::GR>;

template <typename MODEL>
inline constexpr bool usesGR = MODEL::thirdOrderPolicy == ThirdOrderPolicy::GR;

template <typename MODEL>
inline constexpr bool supportedModel = std::is_same_v<MODEL,K15>
  || std::is_same_v<MODEL,K17>
  || std::is_same_v<MODEL,K17L>
  || std::is_same_v<MODEL,K17GR>
  || std::is_same_v<MODEL,WithRegularization<K17,regularization::None>>;

} // namespace olb::cumulant
#endif
