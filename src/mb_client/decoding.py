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

"""Provide the mb-cloud-client API for remote Relay-BP quantum decoding."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import time
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np
import requests

from .exceptions import ServerConnectionError

if TYPE_CHECKING:
    from .client import MBCloudClient


@dataclass
class DecodingResult:
    """Store a remote decoding job and its downloaded result arrays."""

    job: dict[str, Any]
    success: np.ndarray
    predicted_observables: np.ndarray | None = None


class RemoteDecodingJob:
    """Allow querying, waiting for, and reading a decoding job on MB Cloud."""

    def __init__(self, client: MBCloudClient, job_record: dict[str, Any]):
        """Store the client and server job record for subsequent status queries."""
        self.client = client
        self.job_record = job_record
        self.job_id = str(job_record["id"])

    def status(self) -> dict[str, Any]:
        """Fetch the latest job status and progress from the server."""
        return self.client._decoding_request("GET", f"client/jobs/{self.job_id}/")

    def wait(
        self, poll_interval: float = 2.0, timeout: float | None = None
    ) -> dict[str, Any]:
        """Poll until a terminal state; a timeout does not cancel the server-side job."""
        wait_started = time.monotonic()
        while True:
            current_status = self.status()
            if current_status.get("status") in {"completed", "failed", "cancelled"}:
                return current_status
            if timeout is not None and time.monotonic() - wait_started >= timeout:
                raise TimeoutError(f"解码任务 {self.job_id} 等待超时")
            time.sleep(max(0.1, poll_interval))

    def result(
        self, timeout: float | None = None, poll_interval: float = 2.0
    ) -> DecodingResult:
        """Wait for completion and download result chunks in order."""
        final_record = self.wait(poll_interval=poll_interval, timeout=timeout)
        if final_record.get("status") != "completed":
            raise ServerConnectionError(
                final_record.get("error")
                or f"解码任务状态为 {final_record.get('status')}"
            )
        result_chunks = []
        next_shot_start = 0
        while True:
            result_manifest = self.client._decoding_request(
                "GET",
                f"client/jobs/{self.job_id}/result/?shot_start={next_shot_start}",
            )
            current_chunks = result_manifest.get("chunks", [])
            result_chunks.extend(current_chunks)
            if len(current_chunks) < int(result_manifest.get("limit", 1000)):
                break
            next_shot_start = int(current_chunks[-1]["shot_start"]) + int(
                current_chunks[-1]["shots"]
            )
        success_parts = []
        observable_parts = []
        has_observables = False
        for result_chunk in sorted(result_chunks, key=lambda item: item["shot_start"]):
            try:
                chunk_response = self.client.session.get(
                    f"{self.client.base_url}/api/v1/decoding/client/jobs/"
                    f"{self.job_id}/result/{result_chunk['artifact_id']}/",
                    timeout=self.client.timeout,
                )
            except requests.RequestException as error:
                raise ServerConnectionError(f"下载解码结果失败：{error}") from error
            if not chunk_response.ok:
                raise ServerConnectionError(
                    f"无法下载结果分片：HTTP {chunk_response.status_code}"
                )
            with np.load(BytesIO(chunk_response.content), allow_pickle=False) as arrays:
                success_parts.append(np.asarray(arrays["success"], dtype=np.bool_))
                if "predicted_observables" in arrays.files:
                    has_observables = True
                    observable_parts.append(
                        np.asarray(arrays["predicted_observables"], dtype=np.uint8)
                    )
        return DecodingResult(
            job=final_record,
            success=(
                np.concatenate(success_parts)
                if success_parts
                else np.empty(0, dtype=np.bool_)
            ),
            predicted_observables=(
                np.concatenate(observable_parts, axis=0) if has_observables else None
            ),
        )


def _encode_syndrome_array(syndromes: np.ndarray, output_stream: Any) -> int:
    """Write a two-dimensional binary syndrome matrix to a temporary NPY file."""
    syndrome_array = np.asarray(syndromes)
    if (
        syndrome_array.ndim != 2
        or syndrome_array.shape[0] == 0
        or syndrome_array.shape[1] == 0
        or syndrome_array.dtype.kind not in "biu"
    ):
        raise ValueError("syndromes 必须是二维布尔或整数矩阵")
    syndrome_iterator = np.nditer(
        syndrome_array,
        flags=["external_loop", "buffered"],
        op_flags=["readonly"],
        buffersize=1024**2,
    )
    for syndrome_values in syndrome_iterator:
        if np.any((syndrome_values != 0) & (syndrome_values != 1)):
            raise ValueError("syndromes 只能包含 0 和 1")
    if syndrome_array.dtype == np.uint8 and syndrome_array.flags.c_contiguous:
        encoded_array = syndrome_array
    else:
        encoded_array = np.ascontiguousarray(syndrome_array, dtype=np.uint8)
    np.save(output_stream, encoded_array, allow_pickle=False)
    output_stream.flush()
    return output_stream.tell()


def _upload_decoding_artifact(
    client: MBCloudClient, kind: str, content: bytes | bytearray | Path | Any
) -> str:
    """Upload a file sequentially in blocks of at most 4 MiB, then finalize it."""
    if isinstance(content, (str, Path)):
        content_stream = Path(content).open("rb")
        close_stream = True
    elif isinstance(content, (bytes, bytearray)):
        content_stream = BytesIO(content)
        close_stream = True
    else:
        content_stream = content
        close_stream = False
    content_stream.seek(0, 2)
    total_bytes = content_stream.tell()
    content_stream.seek(0)
    if total_bytes <= 0:
        if close_stream:
            content_stream.close()
        raise ValueError("上传文件不能为空")
    try:
        upload_record = client._decoding_request(
            "POST", "uploads/", json={"kind": kind, "total_bytes": total_bytes}
        )
        upload_identifier = upload_record["id"]
        confirmed_offset = int(upload_record["received_bytes"])
        while confirmed_offset < total_bytes:
            content_stream.seek(confirmed_offset)
            block_content = content_stream.read(
                min(4 * 1024 * 1024, total_bytes - confirmed_offset)
            )
            try:
                block_response = client.session.put(
                    f"{client.base_url}/api/v1/decoding/uploads/{upload_identifier}/blocks/",
                    params={"offset": confirmed_offset},
                    data=block_content,
                    headers={"Content-Type": "application/octet-stream"},
                    timeout=client.timeout,
                )
            except requests.RequestException as error:
                raise ServerConnectionError(f"上传解码文件失败：{error}") from error
            if not block_response.ok:
                raise ServerConnectionError(
                    f"上传解码文件失败：HTTP {block_response.status_code}"
                )
            confirmed_offset = int(block_response.json()["received_bytes"])
    finally:
        if close_stream:
            content_stream.close()
    client._decoding_request("POST", f"uploads/{upload_identifier}/complete/")
    return upload_identifier


def submit_decoding(
    client: MBCloudClient,
    model: str | Path | bytes | bytearray,
    syndromes: np.ndarray,
    expected_observables: np.ndarray | None = None,
    *,
    decoder_type: str,
    code_task: str,
    decode_batch: bool = False,
) -> RemoteDecodingJob:
    """Upload decoding inputs and submit a job, optionally using Relay decode_batch."""
    if not isinstance(decode_batch, bool):
        raise ValueError("decode_batch 必须为 bool")
    if decoder_type != "relay-bp":
        raise ValueError("decoder_type must be 'relay-bp'")
    if not isinstance(code_task, str) or not code_task.strip():
        raise ValueError("code_task must be a non-empty string")
    syndrome_array = np.asarray(syndromes)
    expected_array = None
    if expected_observables is not None:
        expected_array = np.asarray(expected_observables)
        if (
            expected_array.ndim != 2
            or syndrome_array.ndim != 2
            or expected_array.shape[0] != syndrome_array.shape[0]
            or expected_array.shape[1] == 0
            or expected_array.dtype.kind not in "biu"
            or np.any((expected_array != 0) & (expected_array != 1))
        ):
            raise ValueError(
                "expected_observables 必须是与 syndromes shots 数相同的二维 0/1 矩阵"
            )
    model_identifier = _upload_decoding_artifact(client, "model", model)
    with tempfile.TemporaryFile() as syndrome_stream:
        _encode_syndrome_array(syndromes, syndrome_stream)
        input_identifier = _upload_decoding_artifact(
            client, "syndromes", syndrome_stream
        )
    expected_identifier = None
    if expected_array is not None:
        with tempfile.TemporaryFile() as expected_stream:
            _encode_syndrome_array(expected_array, expected_stream)
            expected_identifier = _upload_decoding_artifact(
                client, "expected_observables", expected_stream
            )
    request_identifier = uuid4().hex
    submission_body = {
        "model_id": model_identifier,
        "input_id": input_identifier,
        "shots": int(np.asarray(syndromes).shape[0]),
        "decode_batch": decode_batch,
        "decoder_type": decoder_type,
        "code_task": code_task.strip(),
    }
    if expected_identifier is not None:
        submission_body["expected_observables_id"] = expected_identifier
    job_record = client._decoding_request(
        "POST",
        "client/jobs/",
        json=submission_body,
        headers={"Idempotency-Key": request_identifier},
    )
    return RemoteDecodingJob(client, job_record)
