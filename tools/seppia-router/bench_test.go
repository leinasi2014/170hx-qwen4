package main

import (
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

var (
	benchSinkFP  Fingerprint
	benchSinkInt int
)

func buildRealisticCodingPromptBody(toolsTag string) []byte {
	type toolParam struct {
		Type        string   `json:"type"`
		Description string   `json:"description"`
		Enum        []string `json:"enum,omitempty"`
	}
	type toolFunc struct {
		Name        string         `json:"name"`
		Description string         `json:"description"`
		Parameters  map[string]any `json:"parameters"`
	}
	type toolDef struct {
		Type     string   `json:"type"`
		Function toolFunc `json:"function"`
	}

	tools := make([]toolDef, 30)
	for i := 0; i < 30; i++ {
		props := map[string]any{
			"path": toolParam{
				Type:        "string",
				Description: fmt.Sprintf("Absolute workspace file path for tool %02d (%s). Supports nested directories and glob patterns.", i, toolsTag),
			},
			"query": toolParam{
				Type:        "string",
				Description: "Search pattern, AST selector, or diff hunk header to match against the target source tree.",
			},
			"mode": toolParam{
				Type:        "string",
				Description: "Execution mode controlling read-only inspection versus atomic patch application.",
				Enum:        []string{"read", "patch", "verify", "dry_run"},
			},
			"line_start": toolParam{
				Type:        "integer",
				Description: "1-indexed inclusive start line number for bounded slice reads or patch anchors.",
			},
			"line_end": toolParam{
				Type:        "integer",
				Description: "1-indexed inclusive end line number for bounded slice reads or patch anchors.",
			},
			"context_lines": toolParam{
				Type:        "integer",
				Description: "Number of surrounding lines included in unified diff output for deterministic hunk matching.",
			},
			"timeout_ms": toolParam{
				Type:        "integer",
				Description: "Per-invocation deadline in milliseconds before cancelling subprocess execution and returning partial output.",
			},
		}
		tools[i] = toolDef{
			Type: "function",
			Function: toolFunc{
				Name:        fmt.Sprintf("workspace_tool_%02d", i),
				Description: fmt.Sprintf("Structured coding agent tool %02d: inspects files, applies unified diffs, executes targeted tests, and reports diagnostics with exact file offsets.", i),
				Parameters: map[string]any{
					"type":                 "object",
					"additionalProperties": false,
					"required":             []string{"path", "mode"},
					"properties":           props,
				},
			},
		}
	}

	type msg struct {
		Role       string `json:"role"`
		Content    string `json:"content"`
		ToolCallID string `json:"tool_call_id,omitempty"`
	}
	msgs := make([]msg, 0, 40)
	msgs = append(msgs, msg{
		Role: "system",
		Content: "You are a systems engineer optimizing a high-throughput C++20/CUDA inference engine and Go prefix-affinity router.\n" +
			"Rules:\n\t1. Preserve exact wire compatibility and SHA-256 prefix hashes.\n" +
			"\t2. Report \"before\" and \"after\" numbers with median and range.\n" +
			"\t3. Keep diffs minimal, race-free, and zero-allocation on the hot path.\n",
	})

	diffChunk := strings.Join([]string{
		"diff --git a/tools/seppia-router/router.go b/tools/seppia-router/router.go",
		"index 41a9c2e..9e84d11 100644",
		"--- a/tools/seppia-router/router.go",
		"+++ b/tools/seppia-router/router.go",
		"@@ -240,12 +240,18 @@ func (r *Router) Select(fp Fingerprint, exclude map[string]bool) (Selection, error)",
		"-\tif best.isIdleLocked() {",
		"+\tif best.hasFreeSlotLocked() {",
		" \t\treturn reserve(best, RouteVRAMHot, est), nil",
		" \t}",
		"+\t// Admit concurrent shared-prefix requests while running_slots < max_batch.",
		"+\tfmt.Sprintf(\"worker=%q load=%d max_batch=%d\\n\", best.Name, best.loadLocked(), best.effectiveMaxBatchLocked())",
		"\t// Unicode check: café — 日本語 — emoji 🚀",
	}, "\n")

	for i := 1; i < 40; i++ {
		var role string
		switch i % 3 {
		case 1:
			role = "user"
		case 2:
			role = "assistant"
		default:
			role = "tool"
		}
		var sb strings.Builder
		sb.WriteString(fmt.Sprintf("Turn %02d analysis:\n\tInspecting worker scheduling & KV prefix affinity.\n", i))
		for rep := 0; rep < 3; rep++ {
			sb.WriteString(fmt.Sprintf("Chunk %d.%d: \"quoted_key\": \"value\\with\\slashes\"\n", i, rep))
			sb.WriteString(diffChunk)
			sb.WriteString("\n")
		}
		m := msg{Role: role, Content: sb.String()}
		if role == "tool" {
			m.ToolCallID = fmt.Sprintf("call_%04d", i)
		}
		msgs = append(msgs, m)
	}

	payload := map[string]any{
		"model":       "qwen4-35b-a3b",
		"stream":      true,
		"temperature": 0.2,
		"tools":       tools,
		"tool_choice": "auto",
		"messages":    msgs,
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		panic(err)
	}
	return raw
}

func BenchmarkFingerprintChatCodingPrompt(b *testing.B) {
	body := buildRealisticCodingPromptBody("steady-v1")
	if len(body) < 100*1024 || len(body) > 160*1024 {
		b.Fatalf("unexpected benchmark body size: %d bytes (want ~120 KB)", len(body))
	}
	b.ReportMetric(float64(len(body)), "body_B")
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		fp := FingerprintRequest(body, "sess-coding-01")
		if len(fp.Prefixes) != 39 || fp.TotalEstTokens <= 0 {
			b.Fatalf("unexpected fingerprint: prefixes=%d est=%d", len(fp.Prefixes), fp.TotalEstTokens)
		}
		benchSinkFP = fp
	}
}

func BenchmarkFingerprintChatCodingPromptColdTools(b *testing.B) {
	const variants = 128
	bodies := make([][]byte, variants)
	for i := 0; i < variants; i++ {
		bodies[i] = buildRealisticCodingPromptBody(fmt.Sprintf("cold-%03d", i))
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		fp := FingerprintRequest(bodies[i%variants], "sess-coding-cold")
		if len(fp.Prefixes) != 39 || fp.TotalEstTokens <= 0 {
			b.Fatalf("unexpected fingerprint: prefixes=%d est=%d", len(fp.Prefixes), fp.TotalEstTokens)
		}
		benchSinkFP = fp
	}
}

func BenchmarkSaveState(b *testing.B) {
	dir := b.TempDir()
	statePath := filepath.Join(dir, "affinity.json")
	cfg := DefaultConfig()
	cfg.StateFile = statePath
	cfg.Backends = []BackendConfig{
		{Name: "gpu0", URL: "http://127.0.0.1:18090"},
		{Name: "gpu1", URL: "http://127.0.0.1:18091"},
		{Name: "gpu2", URL: "http://127.0.0.1:18092"},
		{Name: "gpu3", URL: "http://192.168.3.207:18090"},
		{Name: "gpu4", URL: "http://192.168.3.207:18091"},
	}
	r, err := NewRouter(cfg, nil)
	if err != nil {
		b.Fatalf("NewRouter: %v", err)
	}
	defer r.Close()

	baseTS := time.Now().UTC().Add(-time.Hour)
	r.mu.Lock()
	for wi, w := range r.workers {
		for s := 0; s < 100; s++ {
			// Populate 100 parked sessions with realistic 64-hex hashes.
			h := fmt.Sprintf("%02x%062x", wi, s+1)
			w.ssdParked.Put(h, 4096+s*512, baseTS.Add(time.Duration(s)*time.Second))
		}
	}
	r.mu.Unlock()

	// Warm one save so directory and file exist.
	if err := r.SaveState(); err != nil {
		b.Fatalf("warmup SaveState: %v", err)
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := r.SaveState(); err != nil {
			b.Fatalf("SaveState: %v", err)
		}
		benchSinkInt++
	}
}
