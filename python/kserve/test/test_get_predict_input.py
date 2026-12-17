# Copyright 2026 The KServe Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math

import numpy as np

from kserve.utils.utils import get_predict_input


def test_v1_null_becomes_nan():
    # JSON has no NaN, so a V1 client sends a missing value as null.
    inputs = get_predict_input({"instances": [[0.3, None], [1.0, 2.0]]})

    assert inputs.shape == (2, 2)
    assert inputs[0][0] == 0.3
    assert math.isnan(inputs[0][1])
    assert inputs[1].tolist() == [1.0, 2.0]


def test_v1_null_becomes_nan_next_to_strings():
    inputs = get_predict_input({"instances": [["a", None], [None, "b"]]})

    assert inputs[0][0] == "a"
    assert math.isnan(inputs[0][1])
    assert math.isnan(inputs[1][0])
    assert inputs[1][1] == "b"


def test_v1_without_null_is_unchanged():
    inputs = get_predict_input({"instances": [[0.3, 0.0], [1.0, 2.0]]})

    assert inputs.dtype == np.float64
    assert inputs.tolist() == [[0.3, 0.0], [1.0, 2.0]]
