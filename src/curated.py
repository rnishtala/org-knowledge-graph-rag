"""Curated OpenTelemetry knowledge layer.

The fetcher (`src/fetch_data.py`) pulls everything that is cleanly *enumerable*
from GitHub — repositories, people, SIGs, collector components, semantic-
convention groups, OTEP titles. This module supplies the stable conceptual
backbone that no single API returns as structured data:

  * the telemetry **signals** (traces, metrics, logs, baggage, profiles),
  * the **specifications** (API, SDK, OTLP, context propagation, resource, …),
  * the core **concepts** (Span, Tracer, Meter, Exporter, Sampler, …),
  * and the cross-repository **dependency / implementation** edges that make
    "what breaks if I change X" answerable.

These facts change slowly and are authored from the public OpenTelemetry
documentation, so the graph stays meaningful even with no network access.
Everything here is merged into the same `corpus.json` the fetcher writes.
"""
from __future__ import annotations

# ---- Signals ---------------------------------------------------------------

SIGNALS = [
    {"id": "signal-traces", "name": "traces",
     "aliases": ["trace", "tracing", "span", "spans"],
     "desc": "Distributed traces: causally-linked spans describing a request's "
             "path through a system."},
    {"id": "signal-metrics", "name": "metrics",
     "aliases": ["metric", "meter", "instrument", "histogram", "counter"],
     "desc": "Numeric measurements over time — counters, gauges, histograms — "
             "produced through instruments and a Meter."},
    {"id": "signal-logs", "name": "logs",
     "aliases": ["log", "logging", "log record", "logrecord"],
     "desc": "Timestamped log records, correlatable with traces via trace and "
             "span ids."},
    {"id": "signal-baggage", "name": "baggage",
     "aliases": ["baggage"],
     "desc": "Key-value context propagated alongside a trace across service "
             "boundaries."},
    {"id": "signal-profiles", "name": "profiles",
     "aliases": ["profile", "profiling", "pprof"],
     "desc": "Continuous profiling data; the newest OpenTelemetry signal, still "
             "in development."},
]

# ---- Specifications --------------------------------------------------------

SPECS = [
    {"id": "spec-api", "name": "API Specification", "area": "api",
     "desc": "The language-agnostic OpenTelemetry API: Tracer, Meter, Logger and "
             "context surfaces that instrumentation calls against."},
    {"id": "spec-sdk", "name": "SDK Specification", "area": "sdk",
     "desc": "The reference implementation contract: span processors, samplers, "
             "metric readers, log record processors, exporters and resource "
             "detection."},
    {"id": "spec-otlp", "name": "OTLP — OpenTelemetry Protocol", "area": "protocol",
     "desc": "The wire protocol (gRPC/HTTP, protobuf) used to export traces, "
             "metrics, logs and profiles between SDKs, the Collector and backends."},
    {"id": "spec-context", "name": "Context & Propagation", "area": "context",
     "desc": "Context propagation: how trace context and baggage cross process "
             "and network boundaries (W3C Trace Context, B3)."},
    {"id": "spec-resource", "name": "Resource", "area": "resource",
     "desc": "The immutable set of attributes describing the entity producing "
             "telemetry (service, host, k8s pod, …)."},
    {"id": "spec-semconv", "name": "Semantic Conventions", "area": "semconv",
     "desc": "Standardized attribute names and values so telemetry from different "
             "sources is comparable (http, db, messaging, k8s, …)."},
    {"id": "spec-collector", "name": "Collector Architecture", "area": "collector",
     "desc": "The pipeline model — receivers, processors, exporters, connectors, "
             "extensions — implemented by the Collector."},
    {"id": "spec-compatibility", "name": "Compatibility & Stability", "area": "stability",
     "desc": "Versioning, stability levels (development/alpha/beta/stable) and the "
             "backward-compatibility guarantees contributors must honor."},
]

# spec_id -> signal_ids it defines/covers
SPEC_COVERS_SIGNAL = {
    "spec-api": ["signal-traces", "signal-metrics", "signal-logs", "signal-baggage"],
    "spec-sdk": ["signal-traces", "signal-metrics", "signal-logs"],
    "spec-otlp": ["signal-traces", "signal-metrics", "signal-logs", "signal-profiles"],
    "spec-context": ["signal-baggage", "signal-traces"],
}

# ---- Concepts --------------------------------------------------------------

CONCEPTS = [
    {"id": "concept-span", "name": "Span",
     "desc": "A single timed operation in a trace, with a name, start/end time, "
             "attributes, events and links."},
    {"id": "concept-trace", "name": "Trace",
     "desc": "A tree of spans sharing a trace id, describing one end-to-end "
             "request."},
    {"id": "concept-tracer", "name": "Tracer",
     "desc": "The API object that creates spans; obtained from a TracerProvider."},
    {"id": "concept-span-context", "name": "SpanContext",
     "desc": "The immutable trace id, span id and flags that identify a span and "
             "are propagated across boundaries."},
    {"id": "concept-meter", "name": "Meter",
     "desc": "The API object that creates metric instruments; obtained from a "
             "MeterProvider."},
    {"id": "concept-instrument", "name": "Instrument",
     "desc": "A counter, gauge or histogram that records measurements."},
    {"id": "concept-log-record", "name": "LogRecord",
     "desc": "A single structured log entry, optionally correlated with a span."},
    {"id": "concept-exporter", "name": "Exporter",
     "desc": "An SDK component that sends spans, metrics or logs to a backend "
             "(often via OTLP)."},
    {"id": "concept-sampler", "name": "Sampler",
     "desc": "An SDK component that decides which spans are recorded and exported."},
    {"id": "concept-span-processor", "name": "SpanProcessor",
     "desc": "An SDK hook invoked on span start/end, e.g. the batch processor that "
             "buffers spans before export."},
    {"id": "concept-metric-reader", "name": "MetricReader",
     "desc": "An SDK component that collects and exports metric data, e.g. the "
             "periodic exporting reader."},
    {"id": "concept-resource", "name": "Resource",
     "desc": "Attributes identifying the telemetry producer, attached to all "
             "signals it emits."},
    {"id": "concept-context", "name": "Context",
     "desc": "The propagation mechanism that carries span context and baggage "
             "through a program and across services."},
    {"id": "concept-propagator", "name": "Propagator",
     "desc": "Serializes and deserializes context (trace context, baggage) into "
             "and out of carriers like HTTP headers."},
    {"id": "concept-baggage", "name": "Baggage",
     "desc": "User-defined key-value pairs propagated with the context."},
    {"id": "concept-instrumentation-scope", "name": "InstrumentationScope",
     "desc": "The (name, version) of the library or module that produced a piece "
             "of telemetry."},
    {"id": "concept-schema-url", "name": "Schema URL",
     "desc": "A URL identifying the semantic-convention schema version a piece of "
             "telemetry conforms to, enabling schema-aware transformations."},
]

# spec_id -> concept_ids it defines
SPEC_DEFINES_CONCEPT = {
    "spec-api": ["concept-span", "concept-trace", "concept-tracer",
                 "concept-span-context", "concept-meter", "concept-instrument",
                 "concept-log-record", "concept-context", "concept-baggage",
                 "concept-instrumentation-scope"],
    "spec-sdk": ["concept-exporter", "concept-sampler", "concept-span-processor",
                 "concept-metric-reader", "concept-resource"],
    "spec-context": ["concept-context", "concept-propagator", "concept-baggage"],
    "spec-resource": ["concept-resource"],
    "spec-semconv": ["concept-schema-url"],
}

# concept_id -> signal_id it primarily relates to
CONCEPT_RELATES_SIGNAL = {
    "concept-span": "signal-traces",
    "concept-trace": "signal-traces",
    "concept-tracer": "signal-traces",
    "concept-span-context": "signal-traces",
    "concept-span-processor": "signal-traces",
    "concept-sampler": "signal-traces",
    "concept-meter": "signal-metrics",
    "concept-instrument": "signal-metrics",
    "concept-metric-reader": "signal-metrics",
    "concept-log-record": "signal-logs",
    "concept-baggage": "signal-baggage",
}

# ---- Cross-repository edges ------------------------------------------------
# Keyed by repository *name* (matched against the fetched org repo list). Only
# edges whose both endpoints exist in the fetched repos are written.

# repo -> repos it depends on
REPO_DEPENDS_ON = {
    "opentelemetry-collector-contrib": ["opentelemetry-collector"],
    "opentelemetry-collector": ["opentelemetry-proto", "opentelemetry-specification"],
    "opentelemetry-collector-releases": ["opentelemetry-collector",
                                         "opentelemetry-collector-contrib"],
    "opentelemetry-go": ["opentelemetry-proto", "opentelemetry-specification"],
    "opentelemetry-go-contrib": ["opentelemetry-go"],
    "opentelemetry-python": ["opentelemetry-proto", "opentelemetry-specification"],
    "opentelemetry-python-contrib": ["opentelemetry-python"],
    "opentelemetry-java": ["opentelemetry-proto", "opentelemetry-specification"],
    "opentelemetry-java-instrumentation": ["opentelemetry-java"],
    "opentelemetry-js": ["opentelemetry-proto", "opentelemetry-specification"],
    "opentelemetry-js-contrib": ["opentelemetry-js"],
    "opentelemetry-dotnet": ["opentelemetry-proto", "opentelemetry-specification"],
    "opentelemetry-dotnet-contrib": ["opentelemetry-dotnet"],
    "opentelemetry-rust": ["opentelemetry-proto", "opentelemetry-specification"],
    "opentelemetry-cpp": ["opentelemetry-proto", "opentelemetry-specification"],
    "opentelemetry-ruby": ["opentelemetry-proto", "opentelemetry-specification"],
    "opentelemetry-php": ["opentelemetry-proto", "opentelemetry-specification"],
    "opentelemetry-go-instrumentation": ["opentelemetry-go"],
    "semantic-conventions": ["opentelemetry-specification"],
    "opentelemetry-proto": ["opentelemetry-specification"],
}

# repo -> spec_ids it implements (SDK/API distributions implement API+SDK specs)
SDK_REPOS = [
    "opentelemetry-go", "opentelemetry-python", "opentelemetry-java",
    "opentelemetry-js", "opentelemetry-dotnet", "opentelemetry-rust",
    "opentelemetry-cpp", "opentelemetry-ruby", "opentelemetry-php",
    "opentelemetry-erlang", "opentelemetry-swift",
]
REPO_IMPLEMENTS_SPEC = {r: ["spec-api", "spec-sdk", "spec-otlp"] for r in SDK_REPOS}
REPO_IMPLEMENTS_SPEC.update({
    "opentelemetry-collector": ["spec-collector", "spec-otlp"],
    "opentelemetry-proto": ["spec-otlp"],
    "semantic-conventions": ["spec-semconv"],
    "opentelemetry-specification": [
        "spec-api", "spec-sdk", "spec-context", "spec-resource", "spec-compatibility"],
})

# Component class -> the signals a component "operates on" in the abstract
# (used only when a manifest has no per-signal stability).
CLASS_DESC = {
    "receiver": "ingests telemetry into a Collector pipeline",
    "processor": "transforms telemetry as it flows through a Collector pipeline",
    "exporter": "sends telemetry from a Collector pipeline to a backend",
    "connector": "links the output of one Collector pipeline to the input of another",
    "extension": "provides Collector capabilities outside the telemetry pipeline",
    "cmd": "is a command-line tool or binary in the Collector repository",
}
