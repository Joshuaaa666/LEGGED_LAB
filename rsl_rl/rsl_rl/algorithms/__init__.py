# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Implementation of different learning algorithms."""

from .distillation import Distillation
from .dwaq_ppo import DWAQPPO
from .ppo import PPO
from .ppo_amp import PPOAMP

__all__ = ["PPO", "DWAQPPO", "Distillation", "PPOAMP"]