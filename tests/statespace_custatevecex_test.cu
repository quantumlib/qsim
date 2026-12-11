// Copyright 2019 Google LLC. All Rights Reserved.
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

#include "statespace_testfixture.h"

#include <cstdint>

#include <custatevecEx.h>

#include "gtest/gtest.h"

#include "../lib/multiprocess_custatevecex.h"
#include "../lib/simulator_custatevecex.h"
#include "../lib/statespace_custatevecex.h"

namespace qsim {

template <class T>
class StateSpaceCuStateVecExTest : public testing::Test {};

using fp_impl = ::testing::Types<float, double>;

TYPED_TEST_SUITE(StateSpaceCuStateVecExTest, fp_impl);

MultiProcessCuStateVecEx mp;

template <typename fp_type>
struct Factory {
  using Simulator = qsim::SimulatorCuStateVecEx<fp_type>;
  using StateSpace = typename Simulator::StateSpace;

  StateSpace CreateStateSpace() const {
    return StateSpace{mp};
  }

  Simulator CreateSimulator() const {
    return Simulator{};
  }
};

TYPED_TEST(StateSpaceCuStateVecExTest, Add) {
  TestAdd(qsim::Factory<TypeParam>());
}

TYPED_TEST(StateSpaceCuStateVecExTest, NormSmall) {
  TestNormSmall(qsim::Factory<TypeParam>());
}

TYPED_TEST(StateSpaceCuStateVecExTest, NormAndInnerProductSmall) {
  TestNormAndInnerProductSmall(qsim::Factory<TypeParam>());
}

TYPED_TEST(StateSpaceCuStateVecExTest, NormAndInnerProduct) {
  TestNormAndInnerProduct(qsim::Factory<TypeParam>());
}

TYPED_TEST(StateSpaceCuStateVecExTest, SamplingSmall) {
  TestSamplingSmall(qsim::Factory<TypeParam>());
}

TYPED_TEST(StateSpaceCuStateVecExTest, SamplingCrossEntropyDifference) {
  TestSamplingCrossEntropyDifference(qsim::Factory<TypeParam>());
}

TYPED_TEST(StateSpaceCuStateVecExTest, Ordering) {
  TestOrdering(qsim::Factory<TypeParam>());
}

TEST(StateSpaceCuStateVecExTest, MeasurementSmall) {
  TestMeasurementSmall(qsim::Factory<float>(), true);
}

TYPED_TEST(StateSpaceCuStateVecExTest, MeasurementLarge) {
//  This test fails.
//  TestMeasurementLarge(qsim::Factory<TypeParam>());
}

TYPED_TEST(StateSpaceCuStateVecExTest, Collapse) {
//  Not implemented.
//  TestCollapse(qsim::Factory<TypeParam>());
}

TEST(StateSpaceCuStateVecExTest, InvalidStateSize) {
  TestInvalidStateSize(qsim::Factory<float>());
}

TYPED_TEST(StateSpaceCuStateVecExTest, BulkSetAmpl) {
//  Not implemented.
//  TestBulkSetAmplitude(qsim::Factory<TypeParam>());
}

TYPED_TEST(StateSpaceCuStateVecExTest, BulkSetAmplExclusion) {
//  Not implemented.
//  TestBulkSetAmplitudeExclusion(qsim::Factory<TypeParam>());
}

TYPED_TEST(StateSpaceCuStateVecExTest, BulkSetAmplDefault) {
//  Not implemented.
//  TestBulkSetAmplitudeDefault(factory);
}

// Regression test for https://github.com/quantumlib/qsim/issues/1146:
// move-assigning over a live state must release the state it replaces.
TEST(StateSpaceCuStateVecExTest, MoveAssignmentReleasesMemory) {
  using StateSpace = Factory<float>::StateSpace;

  const unsigned num_qubits = 24;  // 2^24 complex64 amplitudes = 128 MiB.
  const int64_t state_bytes = (int64_t{1} << num_qubits) * 2 * sizeof(float);

  // Free memory summed over all visible devices: the state may be split
  // across several GPUs.
  auto free_bytes = []() {
    int current = 0, count = 0;
    EXPECT_EQ(cudaGetDevice(&current), cudaSuccess);
    EXPECT_EQ(cudaGetDeviceCount(&count), cudaSuccess);

    int64_t total_free = 0;
    for (int d = 0; d < count; ++d) {
      size_t free = 0, total = 0;
      EXPECT_EQ(cudaSetDevice(d), cudaSuccess);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_EQ(cudaMemGetInfo(&free, &total), cudaSuccess);
      total_free += static_cast<int64_t>(free);
    }

    EXPECT_EQ(cudaSetDevice(current), cudaSuccess);
    return total_free;
  };

  StateSpace state_space = Factory<float>().CreateStateSpace();

  const int64_t baseline = free_bytes();

  {
    auto state = state_space.Create(num_qubits);
    ASSERT_FALSE(state_space.IsNull(state));
    state_space.SetStateZero(state);

    for (unsigned i = 0; i < 4; ++i) {
      state = state_space.Create(num_qubits);
      ASSERT_FALSE(state_space.IsNull(state));
      state_space.SetStateZero(state);
    }

    // Only one state should be live; a leak would hold five.
    EXPECT_LT(baseline - free_bytes(), 2 * state_bytes);

    state = StateSpace::Null();
    EXPECT_LT(baseline - free_bytes(), state_bytes / 2);
  }

  EXPECT_LT(baseline - free_bytes(), state_bytes / 2);
}

}  // namespace qsim

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);

  qsim::mp.Initialize(qsim::MultiProcessCuStateVecEx::Parameter{});

  return RUN_ALL_TESTS();
}
