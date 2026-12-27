# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Optional, Any

import msgspec


class FaultToleranceResult(msgspec.Struct):
    request_id: str
    success: bool
    reason: Optional[str] = None


class FaultToleranceRequest(msgspec.Struct):
    instruction: str
    params: dict[str, Any]
    request_id: str = ""
