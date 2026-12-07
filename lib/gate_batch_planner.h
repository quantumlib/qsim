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

// Physical qubit zones and lookahead batch planning for GateBatchRunner.

#ifndef GATE_BATCH_PLANNER_H_
#define GATE_BATCH_PLANNER_H_

#include <algorithm>
#include <utility>
#include <vector>

#include "gate_batch_pending_gates.h"
#include "gate_batch_types.h"
#include "operation_base.h"
#include "qubit_layout.h"

namespace qsim {

namespace gate_batch_internal {

// The zone boundaries of the physical bit-position layout, fixed for the whole
// run:
//
// 0           lane_qubits      eviction_floor     tile_qubits       num_qubits
// | lane zone |    hot zone    |    remap zone    | tile index bits |
struct QubitZones {
  template <typename Backend>
  static QubitZones ForBackend(
      const Backend& backend, unsigned num_qubits,
      unsigned min_eviction_floor,
      unsigned max_target_qubits = kMinRemapSlots) {
    QubitZones zones;
    zones.num_qubits = num_qubits;
    zones.tile_qubits = backend.TileQubits();
    zones.lane_qubits = backend.LaneQubits();
    zones.eviction_floor =
        zones.ComputeEvictionFloor(min_eviction_floor, max_target_qubits);
    return zones;
  }

  bool IsSingleTile() const { return tile_qubits == num_qubits; }
  unsigned NumHotSlots() const { return eviction_floor - lane_qubits; }
  unsigned NumRemapSlots() const { return tile_qubits - eviction_floor; }
  unsigned TileQubitsAboveLanes() const {
    return tile_qubits > lane_qubits ? tile_qubits - lane_qubits : 0u;
  }

  unsigned lane_qubits = 0;     // end of the lane zone
  unsigned eviction_floor = 0;  // end of the hot zone
  unsigned tile_qubits = 0;     // end of the remap zone
  unsigned num_qubits = 0;

 private:
  static constexpr unsigned kMinRemapSlots = 2;

  unsigned ComputeEvictionFloor(
      unsigned min_eviction_floor, unsigned max_target_qubits) const {
    if (IsSingleTile()) return tile_qubits;

    const auto min_remap_slots = std::max(kMinRemapSlots, max_target_qubits);
    const auto slots_above_min_floor = tile_qubits > min_eviction_floor
                                           ? tile_qubits - min_eviction_floor
                                           : 0u;
    const auto remap_slots = std::min(
        TileQubitsAboveLanes(),
        std::max(slots_above_min_floor, min_remap_slots));
    return tile_qubits - remap_slots;
  }
};

template <typename FP>
class LookaheadGateBatchPlanner {
 public:
  using PendingGateList = gate_batch_internal::PendingGateList<FP>;

  // Reads `pending_gates` and `layout` at each PlanNextGateBatch call, so it
  // always plans from the current state; both must outlive the planner.
  LookaheadGateBatchPlanner(
      const QubitZones& zones, const PendingGateList& pending_gates,
      const QubitLayout& layout, unsigned max_lookahead_seeds)
      : zones_(zones),
        pending_gates_(pending_gates),
        layout_(layout),
        max_lookahead_seeds_(max_lookahead_seeds) {}

  // A seed is the set of remap slots a candidate batch starts with; admitting a
  // gate adds its targets that need slots. Builds one candidate per seed and
  // returns the one with the highest score (the first one built on a tie).
  // There is one seed per pending gate, starting from the slots that gate
  // needs, so a batch can form around work further ahead. The first pending
  // gate's seed is plain greedy, since the walk admits that gate first anyway;
  // it does not count against the lookahead budget.
  GateBatchPlan PlanNextGateBatch() const {
    GateBatchPlan best_plan(zones_.num_qubits);
    double best_score = 0;
    unsigned seeds_used = 0;  // `<=` below: the first, greedy seed is free
    for (const auto* gate = pending_gates_.NextPending();
         gate != nullptr && seeds_used <= max_lookahead_seeds_;
         gate = pending_gates_.NextPending(gate), ++seeds_used) {
      RemapSlotSet seed(zones_.num_qubits);
      if (!TryAdmitQubits(gate->TargetQubits(), seed)) continue;
      auto plan = BuildCandidatePlan(seed);
      const double score = Score(plan);
      if (best_plan.NumGates() == 0 || score > best_score) {
        best_score = score;
        best_plan = std::move(plan);
      }
    }
    return best_plan;
  }

 private:
  // The logical qubits holding a remap slot in a candidate batch, grown as
  // gates are admitted. Qubits below the eviction floor stay in the tile for
  // free and are never added.
  class RemapSlotSet {
   public:
    explicit RemapSlotSet(unsigned num_qubits)
        : contains_qubit_(num_qubits, 0) {}

    bool Contains(unsigned logical_qubit) const {
      return contains_qubit_[logical_qubit];
    }
    unsigned NumSlotsUsed() const { return num_slots_used_; }

    void Add(unsigned logical_qubit) {
      if (Contains(logical_qubit)) return;
      contains_qubit_[logical_qubit] = 1;
      ++num_slots_used_;
    }

   private:
    std::vector<char> contains_qubit_;
    unsigned num_slots_used_ = 0;
  };

  // Per-qubit summary of gates deferred so far in a candidate batch. A later
  // gate may not move past a deferred gate on a shared qubit, except that two
  // diagonal gates may swap order.
  class DeferredGates {
   public:
    explicit DeferredGates(unsigned num_qubits)
        : qubit_state_(num_qubits, State::kNone) {}

    // Whether the gate may run before every gate deferred so far.
    bool CanRunAhead(const PendingGate<FP>& gate) const {
      const auto max_allowed =
          gate.is_diagonal ? State::kDiagonalOnly : State::kNone;
      for (unsigned q : gate.Qubits()) {
        if (qubit_state_[q] > max_allowed) return false;
      }
      return true;
    }

    void Add(const PendingGate<FP>& gate) {
      const auto state =
          gate.is_diagonal ? State::kDiagonalOnly : State::kNonDiagonal;
      for (unsigned q : gate.Qubits()) {
        qubit_state_[q] = std::max(qubit_state_[q], state);
      }
    }

   private:
    enum class State : char { kNone, kDiagonalOnly, kNonDiagonal };

    std::vector<State> qubit_state_;
  };

  GateBatchPlan BuildCandidatePlan(RemapSlotSet& slots) const {
    GateBatchPlan plan(zones_.num_qubits);
    DeferredGates deferred(zones_.num_qubits);

    for (const auto* gate = pending_gates_.NextPending(); gate != nullptr;
         gate = pending_gates_.NextPending(gate)) {
      if (deferred.CanRunAhead(*gate) &&
          TryAdmitQubits(gate->TargetQubits(), slots)) {
        plan.AddGate(gate->index, gate->TargetQubits());
      } else {
        deferred.Add(*gate);
      }
    }

    return plan;
  }

  bool NeedsRemapSlot(unsigned q) const {
    return layout_.PhysicalPositionOf(q) >= zones_.eviction_floor;
  }

  // Adds the gate's qubits to `slots` if the remap zone has room for them.
  bool TryAdmitQubits(const Qubits& qubits, RemapSlotSet& slots) const {
    unsigned new_slots = 0;
    for (unsigned q : qubits) {
      if (!slots.Contains(q) && NeedsRemapSlot(q)) ++new_slots;
    }
    if (slots.NumSlotsUsed() + new_slots > zones_.NumRemapSlots()) return false;

    for (unsigned q : qubits) {
      if (NeedsRemapSlot(q)) slots.Add(q);
    }
    return true;
  }

  // Score in units of gates admitted. Swapping incurs one pass over the
  // state plus a cost for each target swapped into the tile.
  double Score(const GateBatchPlan& plan) const {
    constexpr double kSwapPassCost = 0.5;
    constexpr double kSwapPairCost = 1.0 / 16.0;
    const unsigned num_swaps = CountSwapsNeeded(plan);
    const double swap_cost =
        num_swaps == 0 ? 0.0 : kSwapPassCost + kSwapPairCost * num_swaps;
    return plan.NumGates() - swap_cost;
  }

  unsigned CountSwapsNeeded(const GateBatchPlan& plan) const {
    unsigned count = 0;
    for (unsigned q = 0; q < zones_.num_qubits; ++q) {
      if (plan.TargetQubitMask()[q] &&
          layout_.PhysicalPositionOf(q) >= zones_.tile_qubits) {
        ++count;
      }
    }
    return count;
  }

  const QubitZones zones_;
  const PendingGateList& pending_gates_;
  const QubitLayout& layout_;
  unsigned max_lookahead_seeds_;
};

}  // namespace gate_batch_internal

}  // namespace qsim

#endif  // GATE_BATCH_PLANNER_H_
