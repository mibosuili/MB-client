# Copyright 2026 mibosuili
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Public API for the MB Cloud client SDK."""

from .client import MBCloudClient
from .decoding import DecodingResult, RemoteDecodingJob
from .encoding_generation import RemoteEncodingGeneration
from .exceptions import ClientError, ServerConnectionError
from .execution import MeasurementLevel
from .execution import (ExecutionResult, Job, JobCancelledError,
                        JobExecutionError, JobStatus, ProgramResult,
                        RemoteBackend, RemoteJob, RunOptions)
from .circuit import QuantumCircuit
from .protocol import decode_circuit, encode_circuit, decode_result, encode_result

__all__ = [
    "ClientError",
    "DecodingResult",
    "decode_circuit",
    "decode_result",
    "encode_result",
    "encode_circuit",
    "ExecutionResult",
    "Job",
    "JobCancelledError",
    "JobExecutionError",
    "JobStatus",
    "MBCloudClient",
    "MeasurementLevel",
    "ProgramResult",
    "QuantumCircuit",
    "RemoteBackend",
    "RemoteDecodingJob",
    "RemoteEncodingGeneration",
    "RemoteJob",
    "RunOptions",
    "ServerConnectionError",
]
