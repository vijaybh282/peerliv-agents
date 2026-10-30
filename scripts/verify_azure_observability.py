"""Emit a privacy-safe synthetic trace after deployment configuration is present."""

from __future__ import annotations

import argparse
import os

from shared.observability import configure_azure_observability, peerliv_span


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--service", default="peerliv-observability-verification")
    args = parser.parse_args()

    if os.getenv("PEERLIV_TRACE_CONTENT_ENABLED", "false").lower() == "true":
        raise SystemExit("Synthetic verification requires content capture to be disabled")

    result = configure_azure_observability(args.service)
    if not result.configured:
        raise SystemExit(f"Azure observability is not configured: {result.reason}")

    with peerliv_span(
        "peerliv.synthetic.phase2",
        {
            "peerliv.agent.name": args.service,
            "peerliv.environment": result.environment,
            "peerliv.operation": "synthetic.verification",
            "peerliv.status": "success",
            # Deliberately rejected because it is not allow-listed.
            "user.email": "synthetic-patient@example.invalid",
        },
    ):
        pass

    # The Azure Monitor exporter batches spans. Force the provider to drain so
    # this short-lived verification process cannot exit before export finishes.
    from opentelemetry import trace

    provider = trace.get_tracer_provider()
    force_flush = getattr(provider, "force_flush", None)
    if callable(force_flush) and force_flush(timeout_millis=10_000) is False:
        raise SystemExit("Timed out while flushing the synthetic trace")

    print(
        "Synthetic trace emitted; verify peerliv.synthetic.phase2 in the expected "
        f"workspace for environment={result.environment}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
