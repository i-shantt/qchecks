"""Read listings from a RouterPlus provider manifest.

The manifest format and its JSON Schema are published by RouterPlus at
https://app.routerplus.com/docs/for-providers and
https://app.routerplus.com/docs/provider-manifest.schema.json. The schema is not vendored here:
`qchecks schema fetch` downloads it, and `validate()` uses whatever copy you point it at.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from .client import Endpoint

SCHEMA_URL = "https://app.routerplus.com/docs/provider-manifest.schema.json"
DEFAULT_SCHEMA_PATH = Path(os.environ.get("QCHECKS_SCHEMA", Path.home() / ".cache" / "qchecks" / "provider-manifest.schema.json"))


@dataclass
class Listing:
    provider_id: str
    model_id: str
    endpoint: Endpoint
    context_length: int | None = None
    max_output_tokens: int | None = None
    quantization: str | None = None
    thinking_off: bool = False
    fixed_sampling: bool = False
    tool_calls_only: bool = False
    chat_api: str | None = None
    supported_parameters: dict | None = None
    prompt_usd_per_m: Decimal | None = None
    completion_usd_per_m: Decimal | None = None
    priority: int = 0
    extra: dict = field(default_factory=dict)

    def declares(self, param: str) -> str:
        """'yes', 'no' (map present, key absent) or 'undeclared' (no map).

        RouterPlus reads an absent key as unsupported, but chat-route enforcement "will use them when
        it ships"; until then requests carrying the parameter still reach the listing, so qchecks runs
        undeclared parameters as probes (INFO), never as N/A and never as FAIL.
        """
        if self.supported_parameters is None:
            return "undeclared"
        return "yes" if param in self.supported_parameters else "no"

    def response_formats(self) -> list[str] | None:
        """Declared response_format types, or None when there is no constraint.

        The schema: "Absent = no constraint" (the gateway routes every response_format type to this
        listing), so an absent key, or an absent map, returns None.
        """
        if self.supported_parameters is None:
            return None
        rf = self.supported_parameters.get("response_format")
        return list(rf.get("values", [])) if isinstance(rf, dict) else None

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float | None:
        if self.prompt_usd_per_m is None or self.completion_usd_per_m is None:
            return None
        return float((self.prompt_usd_per_m * prompt_tokens + self.completion_usd_per_m * completion_tokens)
                     / Decimal(1_000_000))


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate(manifest: dict, schema_path: str | Path | None = None) -> list[str]:
    """Validate against the published schema. Returns a list of error strings (empty = valid)."""
    import jsonschema

    p = Path(schema_path) if schema_path else DEFAULT_SCHEMA_PATH
    if not p.exists():
        raise FileNotFoundError(f"schema not found at {p}; run `qchecks schema fetch` or pass --schema")
    schema = json.loads(p.read_text(encoding="utf-8"))
    v = jsonschema.Draft202012Validator(schema)
    errs = sorted(v.iter_errors(manifest), key=lambda e: list(e.absolute_path))
    return [f"{'/'.join(map(str, e.absolute_path)) or '(root)'}: {e.message}" for e in errs]


def _price(model: dict, kind: str) -> Decimal | None:
    for p in model.get("pricing") or []:
        if p.get("type") == kind and p.get("unit") == "token":
            return Decimal(p["cost_usd_per_million"])
    return None


def listings(manifest: dict, model_ids: list[str] | None = None, *, base_url_override: str | None = None,
             overlay: dict | None = None) -> list[Listing]:
    """Text listings of the manifest as Listing objects.

    `overlay` carries qchecks-only settings that have no manifest field, keyed by model id or "*":
    think_off_extra, think_on_extra, extra_body, reasoning (bool), context_cap (int).
    """
    overlay = overlay or {}
    ep = manifest["endpoint"]
    key = os.environ.get(ep["api_key_env"]) if ep.get("api_key_env") else None
    out = []
    for m in manifest["models"]:
        if m.get("output_modality") not in (None, "text"):
            continue
        if model_ids and m["id"] not in model_ids:
            continue
        ov = {**overlay.get("*", {}), **overlay.get(m["id"], {})}
        endpoint = Endpoint(base_url=base_url_override or ep["base_url"], dialect=ep["dialect"],
                            model=m.get("upstream_id") or m["id"], api_key=key,
                            extra_body=dict(ov.get("extra_body", {})),
                            think_off_extra=dict(ov.get("think_off_extra", {})),
                            think_on_extra=dict(ov.get("think_on_extra", {})),
                            drop_sampling=bool(m.get("fixed_sampling")),
                            anthropic_json=ov.get("anthropic_json", "output_config"))
        out.append(Listing(
            provider_id=manifest["provider"]["id"], model_id=m["id"], endpoint=endpoint,
            context_length=m.get("context_length"), max_output_tokens=m.get("max_output_tokens"),
            quantization=m.get("quantization"), thinking_off=bool(m.get("thinking_off")),
            fixed_sampling=bool(m.get("fixed_sampling")), tool_calls_only=bool(m.get("tool_calls_only")),
            chat_api=m.get("chat_api"), supported_parameters=m.get("supported_parameters"),
            prompt_usd_per_m=_price(m, "prompt"), completion_usd_per_m=_price(m, "completion"),
            priority=int(manifest["provider"].get("priority", 0)), extra=ov))
    return out
