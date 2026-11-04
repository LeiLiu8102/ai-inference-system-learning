{{/*
Chart name, following this cluster's convention (see ~/workspace/barker-go/ci/helm/barker-go).
*/}}
{{- define "sglang-inference.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end }}

{{- define "sglang-inference.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{- define "sglang-inference.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Common (non-selector) labels, shared across every component.
*/}}
{{- define "sglang-inference.labels" -}}
helm.sh/chart: {{ include "sglang-inference.chart" . }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
{{- end }}

{{/*
Per-component fullname: pass the root context as `ctx` and the component name
(engine|router|gateway) as `component`, e.g.
{{ include "sglang-inference.componentFullname" (dict "ctx" . "component" "engine") }}
Optionally pass `override` (e.g. .Values.router.nameOverride) to replace the
derived name entirely for that one component, without affecting the others —
used for router/gateway so renaming them doesn't force-recreate the engine
StatefulSet (same chart-wide fullname would, since Helm deletes/recreates any
resource whose rendered name changes).
*/}}
{{- define "sglang-inference.componentFullname" -}}
{{- if .override }}
{{- .override }}
{{- else }}
{{- printf "%s-%s" (include "sglang-inference.fullname" .ctx) .component }}
{{- end }}
{{- end }}

{{/*
Per-component selector labels — same dict-arg calling convention as above.
*/}}
{{- define "sglang-inference.selectorLabels" -}}
app.kubernetes.io/name: {{ include "sglang-inference.name" .ctx }}
app.kubernetes.io/instance: {{ .ctx.Release.Name }}
app.kubernetes.io/component: {{ .component }}
{{- end }}
