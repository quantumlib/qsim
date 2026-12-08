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

// In-place application of disjoint qubit transpositions to a SIMD state space.

#ifndef QUBIT_SWAP_H_
#define QUBIT_SWAP_H_

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>

#if defined(__BMI2__)
#include <immintrin.h>
#endif

#include "qubit_layout.h"

namespace qsim {

namespace qubit_swap_internal {

struct GroupBitSwap {
  unsigned lower_bit;
  unsigned upper_bit;
  uint64_t flip_mask;
};

inline bool IsDisjointSwapSet(
    const std::vector<PositionSwap>& swaps, unsigned num_qubits,
    unsigned lane_qubits) {
  std::vector<char> is_swapped(num_qubits, 0);
  for (const auto& [pos_a, pos_b] : swaps) {
    if (pos_a == pos_b) return false;
    for (unsigned position : {pos_a, pos_b}) {
      if (position < lane_qubits || position >= num_qubits) return false;
      if (is_swapped[position]) return false;
      is_swapped[position] = 1;
    }
  }
  return true;
}

inline uint64_t PartnerGroup(
    uint64_t group, const std::vector<GroupBitSwap>& bit_swaps) {
  auto partner = group;
  for (const GroupBitSwap& bit_swap : bit_swaps) {
    if (((group >> bit_swap.lower_bit) ^ (group >> bit_swap.upper_bit)) & 1) {
      partner ^= bit_swap.flip_mask;
    }
  }
  return partner;
}

// Keep the __restrict loop: std::swap_ranges measured consistently 1-3% slower.
inline void SwapGroupSpans(
    float* __restrict first_span, float* __restrict second_span,
    uint64_t num_floats) {
  for (uint64_t i = 0; i < num_floats; ++i) {
    const auto temporary = first_span[i];
    first_span[i] = second_span[i];
    second_span[i] = temporary;
  }
}

inline unsigned PopCount(uint64_t mask) {
  unsigned count = 0;
  for (; mask != 0; mask &= mask - 1) ++count;
  return count;
}

inline uint64_t ScatterBits(uint64_t bits, uint64_t mask) {
#if defined(__BMI2__)
  return _pdep_u64(bits, mask);
#else
  uint64_t out = 0;
  for (; mask != 0; mask &= mask - 1, bits >>= 1) {
    if (bits & 1) out |= mask & -mask;
  }
  return out;
#endif
}

// Reorders low-bit swaps into a closed B x B block transpose (direct in-place
// COBRA) over up to `max_pairs` lowest low-to-high swap pairs so each far
// destination page is reused B times while hot in cache, L1 TLB, and DRAM rows.
inline bool TryApplyBlockTransposedSwaps(
    float* state, unsigned group_bits, unsigned lane_qubits, unsigned span_bits,
    std::vector<GroupBitSwap> bit_swaps, unsigned num_threads) {
  constexpr unsigned kTilePosLimit = 11;  // 16 KiB = 2^(11 + 3) bytes
  const unsigned tile_bits =
      kTilePosLimit > lane_qubits
          ? std::min(kTilePosLimit - lane_qubits, group_bits)
          : 0;
  if (span_bits >= tile_bits) return false;

  const auto floats_per_group = uint64_t{2} << lane_qubits;
  const auto floats_per_span = floats_per_group << span_bits;

  // 32 B / 64 B spans (NEON, AVX2) need 16 blocks for 512 B-1 KiB strips;
  // >= 128 B spans (AVX-512) already reach 1 KiB strips with 8 blocks so
  // concurrent page streams stay within L1 DTLB and prefetcher limits.
  constexpr unsigned kMaxBlockPairs = 4;
  const unsigned max_pairs = floats_per_span * sizeof(float) <= 64 ? 4 : 3;

  std::sort(bit_swaps.begin(), bit_swaps.end(),
            [](const GroupBitSwap& a, const GroupBitSwap& b) {
              return a.lower_bit < b.lower_bit;
            });

  std::vector<GroupBitSwap> selected;
  std::vector<GroupBitSwap> remaining;
  selected.reserve(max_pairs);
  remaining.reserve(bit_swaps.size());
  uint64_t selected_mask = 0;
  for (const GroupBitSwap& bit_swap : bit_swaps) {
    if (selected.size() < max_pairs && bit_swap.lower_bit < tile_bits &&
        bit_swap.upper_bit >= tile_bits) {
      selected.push_back(bit_swap);
      selected_mask |= bit_swap.flip_mask;
    } else {
      remaining.push_back(bit_swap);
    }
  }
  if (selected.empty()) return false;

  const uint64_t all_mask =
      group_bits >= 64 ? ~uint64_t{0} : (uint64_t{1} << group_bits) - 1;
  const uint64_t span_mask = (uint64_t{1} << span_bits) - 1;
  const uint64_t outer_mask = all_mask & ~selected_mask & ~span_mask;
  const int64_t num_outer = int64_t{1} << PopCount(outer_mask);
  if (num_outer < int64_t{4} * num_threads) return false;

  const unsigned num_pairs = static_cast<unsigned>(selected.size());
  const unsigned num_blocks = 1u << num_pairs;
  uint64_t low_offsets[1u << kMaxBlockPairs];
  uint64_t high_offsets[1u << kMaxBlockPairs];
  for (unsigned idx = 0; idx < num_blocks; ++idx) {
    uint64_t lo = 0;
    uint64_t hi = 0;
    for (unsigned j = 0; j < num_pairs; ++j) {
      if ((idx >> j) & 1u) {
        lo |= uint64_t{1} << selected[j].lower_bit;
        hi |= uint64_t{1} << selected[j].upper_bit;
      }
    }
    low_offsets[idx] = lo * floats_per_group;
    high_offsets[idx] = hi * floats_per_group;
  }

  // `remaining` only touches bits inside `outer_mask`, so PartnerGroup is an
  // involution on `base`. Visiting only `base_partner >= base` swaps each
  // outer pair once; when `base_partner == base`, only the upper triangle
  // (`l > h`) is swapped to skip diagonal fixed points.
#pragma omp parallel for schedule(static) num_threads(num_threads)
  for (int64_t oi = 0; oi < num_outer; ++oi) {
    const uint64_t base =
        ScatterBits(static_cast<uint64_t>(oi), outer_mask);
    const uint64_t base_partner = PartnerGroup(base, remaining);
    if (base_partner < base) continue;

    float* src = state + base * floats_per_group;
    float* dst = state + base_partner * floats_per_group;
    const bool same_outer = (base_partner == base);
    for (unsigned h = 0; h < num_blocks; ++h) {
      float* src_strip = src + high_offsets[h];
      const uint64_t h_low = low_offsets[h];
      for (unsigned l = same_outer ? h + 1 : 0; l < num_blocks; ++l) {
        SwapGroupSpans(
            src_strip + low_offsets[l], dst + high_offsets[l] + h_low,
            floats_per_span);
      }
    }
  }
  return true;
}

}  // namespace qubit_swap_internal

// Swaps disjoint pairs of bit positions at or above `lane_qubits`.
// Positions `[0, lane_qubits)` select lanes inside each SIMD lane group
// (`floats_per_group` floats), while positions `[lane_qubits, num_qubits)` are
// bits `[0, num_qubits - lane_qubits)` of the lane-group index.
inline void ApplyBitPairSwaps(
    float* state, unsigned num_qubits, unsigned lane_qubits,
    const std::vector<PositionSwap>& swaps, unsigned num_threads) {
  if (swaps.empty()) return;
  assert(
      qubit_swap_internal::IsDisjointSwapSet(swaps, num_qubits, lane_qubits));

  std::vector<qubit_swap_internal::GroupBitSwap> bit_swaps;
  bit_swaps.reserve(swaps.size());
  auto span_bits = num_qubits - lane_qubits;
  for (const auto& [pos_a, pos_b] : swaps) {
    const auto lower = std::min(pos_a, pos_b) - lane_qubits;
    const auto upper = std::max(pos_a, pos_b) - lane_qubits;
    bit_swaps.push_back(
        {lower, upper, (uint64_t{1} << lower) | (uint64_t{1} << upper)});
    span_bits = std::min(span_bits, lower);
  }

  const unsigned group_bits = num_qubits - lane_qubits;
  if (qubit_swap_internal::TryApplyBlockTransposedSwaps(
          state, group_bits, lane_qubits, span_bits, bit_swaps, num_threads)) {
    return;
  }

  // Beyond the SIMD lane bits, no swap in this pass touches the lowest
  // `span_bits` bits of the group index, so `2^span_bits` consecutive lane
  // groups (`floats_per_span` contiguous floats) map to a contiguous partner
  // block and can be swapped together.
  const auto floats_per_group = uint64_t{2} << lane_qubits;
  const auto floats_per_span = floats_per_group << span_bits;
  const int64_t num_spans = int64_t{1} << (group_bits - span_bits);

  // PartnerGroup is symmetric over disjoint bit swaps: if group A maps to B,
  // then B maps back to A. Checking `partner > group` swaps each pair once at
  // its lower index and skips groups that map to themselves.
#pragma omp parallel for schedule(static) num_threads(num_threads)
  for (int64_t span = 0; span < num_spans; ++span) {
    const auto group = uint64_t(span) << span_bits;
    const auto partner = qubit_swap_internal::PartnerGroup(group, bit_swaps);

    if (partner > group) {
      qubit_swap_internal::SwapGroupSpans(
          state + group * floats_per_group, state + partner * floats_per_group,
          floats_per_span);
    }
  }
}

}  // namespace qsim

#endif  // QUBIT_SWAP_H_
