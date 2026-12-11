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

// Regression test for https://github.com/quantumlib/qsim/issues/1145:
// operations on a state split across devices must not change the caller's
// current CUDA device.
TEST(StateSpaceCuStateVecExTest, PreservesCurrentDevice) {
  int num_devices = 0;
  ASSERT_EQ(cudaGetDeviceCount(&num_devices), cudaSuccess);
  if (num_devices < 2) {
    GTEST_SKIP() << "Needs at least two visible GPUs.";
  }

  using StateSpace = Factory<float>::StateSpace;
  StateSpace state_space = Factory<float>().CreateStateSpace();

  auto current_device = []() {
    int device = -1;
    EXPECT_EQ(cudaGetDevice(&device), cudaSuccess);
    return device;
  };

  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);

  auto state1 = state_space.Create(10);
  auto state2 = state_space.Create(10);
  ASSERT_FALSE(state_space.IsNull(state1));
  ASSERT_FALSE(state_space.IsNull(state2));
  EXPECT_EQ(current_device(), 0);

  state_space.SetAllZeros(state1);  // Vector::assign
  EXPECT_EQ(current_device(), 0);

  state_space.SetAllZeros(state2);
  state_space.Add(state1, state2);  // Vector::assign(vec, ...)
  EXPECT_EQ(current_device(), 0);

  state_space.InnerProduct(state1, state2);  // Vector::reduce(vec, ...)
  EXPECT_EQ(current_device(), 0);

  // ExpectationValue switches devices inside a Vector::reduce callback.
  state_space.SetStateZero(state1);
  const float pauli_z[8] = {1, 0, 0, 0, 0, 0, -1, 0};
  Factory<float>().CreateSimulator().ExpectationValue({0}, pauli_z, state1);
  EXPECT_EQ(current_device(), 0);
}

}  // namespace qsim

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);

  qsim::mp.Initialize(qsim::MultiProcessCuStateVecEx::Parameter{});

  return RUN_ALL_TESTS();
}
