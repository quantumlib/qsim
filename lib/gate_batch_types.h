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

#ifndef GATE_BATCH_TYPES_H_
#define GATE_BATCH_TYPES_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "matrix.h"
#include "operation_base.h"

namespace qsim {
namespace gate_batch_internal {

// A batch of gates from the pending list, in execution order.
class GateBatchPlan {
 public:
  explicit GateBatchPlan(unsigned num_qubits) : target_qubit_mask_(num_qubits) {}

  void AddGate(std::size_t pending_index, const Qubits& targets) {
    pending_gate_indices_.push_back(pending_index);
    for (unsigned q : targets) target_qubit_mask_[q] = 1;
  }

  std::size_t NumGates() const { return pending_gate_indices_.size(); }

  const std::vector<std::size_t>& PendingGateIndices() const {
    return pending_gate_indices_;
  }

  // Indexed by logical qubit. Each marked target must fit in the tile.
  const std::vector<char>& TargetQubitMask() const { return target_qubit_mask_; }

 private:
  std::vector<std::size_t> pending_gate_indices_;
  std::vector<char> target_qubit_mask_;
};

// Gate in physical qubit order, ready for the backend to apply to a tile.
template <typename FP>
struct ExecutableGate {
  Qubits qubits;
  Matrix<FP> matrix;
  Qubits controls;                 // physical positions inside the tile
  uint64_t control_values = 0;     // bit i belongs to controls[i]
  uint64_t tile_control_mask = 0;  // positions relative to the tile index
  uint64_t tile_control_values = 0;
};

}  // namespace gate_batch_internal
}  // namespace qsim

#endif  // GATE_BATCH_TYPES_H_
