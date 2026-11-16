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

"""Submit remote encoding jobs and query, cancel, or download their artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import requests
import time

from .exceptions import ServerConnectionError


@dataclass
class RemoteEncodingGeneration:
    """Represent a remote encoding generation job."""

    client: Any
    record: dict[str, Any]

    @property
    def job_id(self) -> str:
        return str(self.record["id"])

    def status(self) -> dict[str, Any]:
        """Fetch the latest job status and generation parameters."""
        return self.client._decoding_request("GET", f"encoding/jobs/{self.job_id}/")

    def cancel(self) -> None:
        """Cancel a generation job that is queued or running."""
        self.client._decoding_request("DELETE", f"encoding/jobs/{self.job_id}/")

    def wait(
        self, poll_interval: float = 2.0, timeout: float | None = None
    ) -> dict[str, Any]:
        """Poll until completion, failure, or cancellation; timeout leaves the job running."""
        started_at = time.monotonic()
        while True:
            current_record = self.status()
            if current_record.get("status") in {"completed", "failed", "cancelled"}:
                return current_record
            if timeout is not None and time.monotonic() - started_at >= timeout:
                raise TimeoutError(f"编码生成任务 {self.job_id} 等待超时")
            time.sleep(max(0.1, poll_interval))

    def download(self) -> bytes:
        """Download the ZIP archive containing the DEM, decoder NPZ, circuit, and metadata."""
        response = self.client.session.get(
            f"{self.client.base_url}/api/v1/decoding/encoding/jobs/"
            f"{self.job_id}/result/",
            timeout=self.client.timeout,
        )
        if not response.ok:
            raise ServerConnectionError(
                f"编码产物下载失败：HTTP {response.status_code}"
            )
        return response.content


def submit_encoding_generation(
    client: Any, **parameters: Any
) -> RemoteEncodingGeneration:
    """Submit Stim-compatible parameters; a CPU worker performs the generation."""
    request_id = uuid4().hex
    record = client._decoding_request(
        "POST",
        "encoding/jobs/",
        json=parameters,
        headers={"Idempotency-Key": request_id},
    )
    return RemoteEncodingGeneration(client, record)
