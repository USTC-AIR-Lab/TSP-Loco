# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

from legged_gym import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR
from .base.legged_robot import LeggedRobot
from legged_gym.envs.go2.go2_config import Go2RoughCfg, Go2RoughCfgPPO
from legged_gym.utils.task_registry import task_registry

task_registry.register( "go2", LeggedRobot, Go2RoughCfg(), Go2RoughCfgPPO() )

from legged_gym.envs.go2_recovery.go2_recovery_config import Go2RecoveryCfg, Go2RecoveryCfgPPO
from legged_gym.envs.go2_recovery.go2_recovery import GO2_Recovery
task_registry.register( "go2_recovery", GO2_Recovery, Go2RecoveryCfg(), Go2RecoveryCfgPPO() )

from legged_gym.envs.go2_stairs.go2_stairs_config import Go2StairsCfg, Go2StairsCfgPPO
from legged_gym.envs.go2_stairs.go2_stairs import GO2_Stairs
task_registry.register( "go2_stairs", GO2_Stairs, Go2StairsCfg(), Go2StairsCfgPPO() )

from legged_gym.envs.go2_qrc.go2_qrc_config import Go2QRCCfg, Go2QRCCfgPPO
from legged_gym.envs.go2_qrc.go2_qrc import GO2_QRC
task_registry.register( "go2_qrc", GO2_QRC, Go2QRCCfg(), Go2QRCCfgPPO() )

from legged_gym.envs.go2_qrc.pallets_config import PalletsCfg, PalletsCfgPPO
from legged_gym.envs.go2_qrc.go2_qrc import GO2_QRC
task_registry.register( "pallets", GO2_QRC, PalletsCfg(), PalletsCfgPPO() )

from legged_gym.envs.go2_qrc.krails_config import KRailsCfg, KRailsCfgPPO
from legged_gym.envs.go2_qrc.go2_qrc import GO2_QRC
task_registry.register( "krails", GO2_QRC, KRailsCfg(), KRailsCfgPPO() )

from legged_gym.envs.go2_qrc.terrain_a_config import TerrainACfg, TerrainACfgPPO
from legged_gym.envs.go2_qrc.terrain_d_config import TerrainDCfg, TerrainDCfgPPO
# Separate manuscript entries with the author-confirmed training mixtures.
task_registry.register("terrain_a", GO2_QRC, TerrainACfg(), TerrainACfgPPO())
task_registry.register("terrain_d", GO2_QRC, TerrainDCfg(), TerrainDCfgPPO())

from legged_gym.envs.go2_qrc.stepfield_config import StepfieldCfg, StepfieldCfgPPO
from legged_gym.envs.go2_qrc.go2_qrc import GO2_QRC
task_registry.register( "stepfield", GO2_QRC, StepfieldCfg(), StepfieldCfgPPO() )

from legged_gym.envs.go2_qrc.stepover_config import StepoverCfg, StepoverCfgPPO
from legged_gym.envs.go2_qrc.go2_qrc import GO2_QRC
task_registry.register( "stepover", GO2_QRC, StepoverCfg(), StepoverCfgPPO() )
