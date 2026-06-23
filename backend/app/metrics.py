from prometheus_client import Counter, Histogram

ai_calls_total = Counter(
    "gateway_ai_calls_total",
    "AI calls routed by the gateway",
    ["slug", "provider", "model", "status"],
)

ai_latency_seconds = Histogram(
    "gateway_ai_latency_seconds",
    "Upstream AI call latency",
    ["slug", "provider"],
)

ai_fallbacks_total = Counter(
    "gateway_ai_fallbacks_total",
    "Times the gateway fell back to the secondary provider",
    ["slug"],
)
