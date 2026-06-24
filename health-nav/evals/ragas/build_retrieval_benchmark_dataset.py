import argparse
import json
import os
from pathlib import Path
from typing import Any

import httpx


DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parents[1] / "ragas_cases" / "retrieval_benchmark_export.generated.json"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export PeerLiv search-miss and low-feedback traces as retrieval benchmark cases."
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("PEERLIV_API_BASE", "https://localhost:7025"),
        help="PeerLiv ASP.NET API base URL.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--label", help="Filter by benchmark label, e.g. no_result or weak_result.")
    parser.add_argument("--from-utc", help="Include traces created at or after this UTC timestamp.")
    parser.add_argument("--to-utc", help="Include traces created at or before this UTC timestamp.")
    parser.add_argument("--retrieval-mode", default="current_search")
    parser.add_argument(
        "--bearer-token",
        default=os.getenv("PEERLIV_ADMIN_BEARER_TOKEN"),
        help="Admin bearer token. Defaults to PEERLIV_ADMIN_BEARER_TOKEN.",
    )
    parser.add_argument(
        "--allow-invalid-cert",
        action="store_true",
        help="Allow localhost HTTPS dev certificates.",
    )
    args = parser.parse_args()

    payload = fetch_export(args)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(format_summary(payload, args.output))
    return 0


def fetch_export(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.base_url.rstrip("/")
    url = f"{base_url}/api/admin/ai-traces/search-benchmarks/export"
    params = {
        "limit": args.limit,
        "retrievalMode": args.retrieval_mode,
    }
    if args.label:
        params["label"] = args.label
    if args.from_utc:
        params["fromUtc"] = args.from_utc
    if args.to_utc:
        params["toUtc"] = args.to_utc

    headers = {}
    if args.bearer_token:
        headers["Authorization"] = f"Bearer {args.bearer_token}"

    response = httpx.get(
        url,
        params=params,
        headers=headers,
        timeout=30.0,
        verify=not args.allow_invalid_cert,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise ValueError("Benchmark export response must be a JSON object with an items array.")
    return payload


def format_summary(payload: dict[str, Any], output: Path) -> str:
    label_counts = payload.get("labelCounts") or payload.get("label_counts") or {}
    label_text = ", ".join(f"{key}={value}" for key, value in sorted(label_counts.items()))
    return (
        f"Wrote {payload.get('exported', len(payload.get('items') or []))} benchmark case(s) "
        f"to {output}. Labels: {label_text or 'none'}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
