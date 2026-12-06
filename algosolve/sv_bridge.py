"""
algosolve.sv_bridge — Drop-In C11+OpenMP BF16LinearRealizer for `structural-vision`.

Satisfies `structural-vision.operator.linear.bf16.exact-rational-round.v1` bit-for-bit
using `LIB.algo_bf16_linear_rne` (binary64 accumulation + single IEEE 754 RNE rounding to BF16)
and emits receipts independently verifiable by `structural_vision.BF16LinearVerifier`.
"""
from __future__ import annotations

import ctypes
import hashlib
import time
from typing import Any

import numpy as np

from ._native import LIB


def make_c11_bf16_realizer(plan: Any) -> Any:
    """Instantiate a drop-in C11+OpenMP BF16LinearRealizer compatible with structural-vision."""
    from structural_vision import (
        BF16LinearPlan,
        BF16LinearRealizer,
        BF16_LINEAR_OPERATION,
        RealizationRequest,
        ResourceVector,
    )
    from structural_vision.bf16_linear import (
        BF16_LINEAR_OUTPUT_DOMAIN,
        BF16_LINEAR_OUTPUT_SCHEMA,
        BF16LinearRealizationError,
        MAX_WINDOW,
    )
    from structural_vision.contracts import (
        EpistemicStatus,
        ObservationReceipt,
        canonical_digest,
    )
    from structural_vision.realization import RealizationResponse, RealizerSpec

    class AlgoSolveBF16LinearRealizer(BF16LinearRealizer):
        """Bare-metal C11+OpenMP drop-in backend for structural-vision BF16LinearPlan."""

        def __init__(self, p: BF16LinearPlan) -> None:
            super().__init__(p)
            self._spec = RealizerSpec(
                "algosolve.c11-openmp-bf16-linear-candidate",
                "1",
                (BF16_LINEAR_OPERATION,),
                numerical_semantics="binary64-c11-openmp-single-rne-to-bfloat16",
                evidence_tier="local",
            )

        def execute(self, request: RealizationRequest) -> RealizationResponse:
            if not self.supports(request):
                raise BF16LinearRealizationError("request is outside the BF16 linear plan")
            started = time.perf_counter_ns()

            in_dim = self.plan.input_features
            out_dim = self.plan.output_features
            x_u16 = np.ascontiguousarray(np.frombuffer(request.data_ground.data, dtype="<u2"))
            total_w_bytes = out_dim * in_dim * 2
            if total_w_bytes <= MAX_WINDOW:
                w_bytes = self.plan.weight_stream.read_range(0, total_w_bytes)
            else:
                w_bytes = b"".join(
                    self.plan.weight_stream.read_range(off, min(MAX_WINDOW, total_w_bytes - off))
                    for off in range(0, total_w_bytes, MAX_WINDOW)
                )
            w_u16 = np.ascontiguousarray(np.frombuffer(w_bytes, dtype="<u2"))
            b_u16 = (
                np.ascontiguousarray(
                    np.frombuffer(self.plan.bias_stream.to_bytes(max_bytes=MAX_WINDOW), dtype="<u2")
                )
                if self.plan.bias_stream
                else None
            )
            y_u16 = np.empty(out_dim, dtype="<u2")

            LIB.algo_bf16_linear_rne(
                out_dim,
                in_dim,
                w_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                x_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                b_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)) if b_u16 is not None else None,
                y_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            )

            output_bytes = y_u16.tobytes()
            output_payload = {
                "schema": BF16_LINEAR_OUTPUT_SCHEMA,
                "operation": BF16_LINEAR_OPERATION,
                "node_id": self.plan.node_id,
                "graph_digest": self.plan.graph.digest,
                "plan_digest": self.plan.digest,
                "input_source_digest": request.data_ground.source.digest,
                "weight_stream_digest": self.plan.weight_stream.digest,
                "bias_stream_digest": self.plan.bias_stream.digest if self.plan.bias_stream else None,
                "output_value_id": self.plan.output_value_id,
                "dtype": "BF16",
                "shape": [out_dim],
                "values_le_hex": output_bytes.hex(),
                "values_sha256": hashlib.sha256(output_bytes).hexdigest(),
            }
            output_digest = canonical_digest(BF16_LINEAR_OUTPUT_DOMAIN, output_payload)
            elapsed = time.perf_counter_ns() - started
            estimate = self.plan.estimate(request)
            resources = ResourceVector(latency_ns=elapsed, bytes_read=estimate.bytes_read)
            representation = self.plan.representation(request)
            receipt = ObservationReceipt(
                source=request.data_ground.source,
                representation=representation,
                ground=self.plan.graph.model_ground.ref,
                intention=request.intention,
                realizer=self.spec,
                status=EpistemicStatus.BOUNDED,
                resources=resources,
                output_digest=output_digest,
                evidence_scope="observed-range",
            )
            return RealizationResponse(
                request_digest=request.digest,
                realizer=self.spec,
                output_payload=output_payload,
                output_digest_domain=BF16_LINEAR_OUTPUT_DOMAIN,
                output_digest=output_digest,
                measured_resources=resources,
                receipt=receipt,
            )

    return AlgoSolveBF16LinearRealizer(plan)
