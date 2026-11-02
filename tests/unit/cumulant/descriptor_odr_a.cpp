// SPDX-License-Identifier: GPL-2.0-or-later
#include <type_traits>
#include <array>
#include "utilities/fraction.h"
#include "descriptor/functions.h"
#include "descriptor/definition/cum.h"
int value(){return olb::descriptors::cum_data::velocityIndices<3,27>[0][0];}
