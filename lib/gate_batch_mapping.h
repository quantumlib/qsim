// Copyright 2026 Google LLC. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef GATE_BATCH_MAPPING_H_
#define GATE_BATCH_MAPPING_H_

#include <algorithm>
#include <cstdint>
#include <utility>
#include <variant>
#include <vector>

#include "gate.h"
#include "gate_batch_pending_gates.h"
#include "matrix.h"
#include "qubit_layout.h"

namespace qsim {
namespace gate_batch_internal {

template <typename FP>
using MappedGate = std::variant<Gate<FP>, ControlledGate<FP>>;

// Sorts the qubits in ascending order, as the simulator expects, and permutes
// the matrix to match.
template <typename FP>
void NormalizeGateQubitOrder(
    Qubits& qubits, Matrix<FP>& matrix) {
  if (qubits.size() < 2) return;
  auto permutation = NormalToGateOrderPermutation(qubits);
  if (!permutation.empty()) {
    MatrixShuffle(permutation, qubits.size(), matrix);
    std::sort(qubits.begin(), qubits.end());
  }
}

// Returns `raw_gate` rewritten to act on the physical positions that `layout`
// stores its logical qubits at, with the qubits sorted as the simulator
// expects.
template <typename FP>
Gate<FP> MakePhysicalGate(
    const Gate<FP>& raw_gate, const QubitLayout& layout, unsigned time) {
  // kind, params and swapped keep their zero defaults; the fuser ignores
  // them.
  Gate<FP> physical_gate{};
  physical_gate.time = time;
  for (unsigned q : raw_gate.qubits) {
    physical_gate.qubits.push_back(layout.PhysicalPositionOf(q));
  }
  physical_gate.matrix = raw_gate.matrix;
  NormalizeGateQubitOrder(physical_gate.qubits, physical_gate.matrix);
  return physical_gate;
}

// Target matrix order and control-value order are independent. Sorting the
// mapped controls must move each required value with its control qubit.
template <typename FP>
MappedGate<FP> MakeMappedGate(
    const PendingGate<FP>& pending, const QubitLayout& layout, unsigned time) {
  auto target = MakePhysicalGate(*pending.gate, layout, time);
  if (pending.controlled_gate == nullptr) return target;

  struct MappedControl {
    unsigned position;
    unsigned value;
  };
  const auto& raw = *pending.controlled_gate;
  std::vector<MappedControl> controls;
  controls.reserve(raw.controlled_by.size());
  for (unsigned i = 0; i < raw.controlled_by.size(); ++i) {
    controls.push_back({layout.PhysicalPositionOf(raw.controlled_by[i]),
                        unsigned((raw.cmask >> i) & 1)});
  }
  std::sort(controls.begin(), controls.end(), [](const auto& a, const auto& b) {
    return a.position < b.position;
  });

  ControlledGate<FP> physical;
  static_cast<Gate<FP>&>(physical) = std::move(target);
  physical.cmask = 0;
  for (const MappedControl& control : controls) {
    physical.cmask |=
        uint64_t{control.value} << physical.controlled_by.size();
    physical.controlled_by.push_back(control.position);
  }
  return physical;
}

}  // namespace gate_batch_internal
}  // namespace qsim

#endif  // GATE_BATCH_MAPPING_H_
