package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"hash"
	"strings"
	"sync"
	"unicode/utf16"
	"unicode/utf8"
)

const (
	prefixHashDomain          = "seppia-prefix-v1"
	prefixHashDomainAnthropic = "seppia-prefix-anthropic-v1"
	prefixHashDomainResponses = "seppia-prefix-responses-v1"
	estTokensPerImage         = 2000
	estBytesPerTextToken      = 4
)

type PrefixEntry struct {
	Hash      string
	EstTokens int
	MsgIdx    int
}

type Fingerprint struct {
	Prefixes           []PrefixEntry
	TotalEstTokens     int
	MinPrefixIdx       int
	PromptCacheKey     string
	PreviousResponseID string
	StoreDisabled      bool
}

func (f Fingerprint) Empty() bool {
	return len(f.Prefixes) == 0
}

func (f Fingerprint) RootHash() string {
	if len(f.Prefixes) == 0 {
		return ""
	}
	return f.Prefixes[0].Hash
}

func (f Fingerprint) DeepestHash() string {
	if len(f.Prefixes) == 0 {
		return ""
	}
	return f.Prefixes[len(f.Prefixes)-1].Hash
}

// FingerprintRequest extracts rolling SHA-256 prefix keys and cumulative token
// estimates from a /v1/chat/completions JSON body using a zero-copy byte scanner
// directly over rawBody (zero duplication of large base64 images).
// Shared system/developer-only prefixes (idx < minPrefixIdx) are never emitted
// as standalone keys to prevent cross-session collisions.
func FingerprintRequest(rawBody []byte, sessionIDHeader string) Fingerprint {
	var fp Fingerprint
	trimmed := bytes.TrimSpace(rawBody)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
		return fp
	}

	var (
		messagesRaw   []byte
		toolsRaw      []byte
		toolChoiceRaw []byte
		pckRaw        []byte
	)

	sc := jsonScanner{data: trimmed}
	if !sc.scanObject(func(key, val []byte) bool {
		switch string(key) {
		case "messages":
			messagesRaw = val
		case "tools":
			toolsRaw = val
		case "tool_choice":
			toolChoiceRaw = val
		case "prompt_cache_key":
			pckRaw = val
		}
		return true
	}) {
		fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
		return fp
	}

	fp.PromptCacheKey = decodeJSONStringSlice(pckRaw)

	if len(messagesRaw) == 0 || messagesRaw[0] != '[' {
		fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
		return fp
	}

	var msgs [][]byte
	minPrefixIdx := -1

	msgArr := jsonScanner{data: messagesRaw}
	if !msgArr.scanArray(func(elem []byte) bool {
		idx := len(msgs)
		msgs = append(msgs, elem)
		if minPrefixIdx < 0 {
			role := extractMessageRole(elem)
			if role != "system" && role != "developer" {
				minPrefixIdx = idx
			}
		}
		return true
	}) {
		fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
		return fp
	}

	if len(msgs) == 0 {
		fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
		return fp
	}
	if minPrefixIdx < 0 {
		minPrefixIdx = len(msgs) - 1
	}
	fp.MinPrefixIdx = minPrefixIdx

	h := acquirePrefixHasher()
	defer releasePrefixHasher(h)
	h.writeTaggedString("dom", prefixHashDomain)

	sid := strings.TrimSpace(sessionIDHeader)
	if fp.PromptCacheKey != "" {
		h.writeTaggedString("pck", fp.PromptCacheKey)
	}
	if sid != "" {
		h.writeTaggedString("sid", sid)
	}

	var cumTextBytes int64
	var cumImages int

	if !isEmptyJSONListOrNull(toolsRaw) {
		n := writeTaggedCanonicalToolsJSON(h, "tools", toolsRaw)
		cumTextBytes += int64(n)
	}
	if !isNullOrEmpty(toolChoiceRaw) {
		n := writeTaggedCanonicalJSON(h, "tc", toolChoiceRaw)
		cumTextBytes += int64(n)
	}

	for i := 0; i < minPrefixIdx; i++ {
		tb, imgs := hashMessageRaw(h, msgs[i])
		cumTextBytes += tb
		cumImages += imgs
	}

	fp.Prefixes = make([]PrefixEntry, 0, len(msgs)-minPrefixIdx)
	var sumBuf [sha256.Size]byte
	var hexBuf [sha256.Size * 2]byte
	for i := minPrefixIdx; i < len(msgs); i++ {
		tb, imgs := hashMessageRaw(h, msgs[i])
		cumTextBytes += tb
		cumImages += imgs

		sum := h.sum(sumBuf[:0])
		hex.Encode(hexBuf[:], sum)
		est := int(cumTextBytes/estBytesPerTextToken) + cumImages*estTokensPerImage
		fp.Prefixes = append(fp.Prefixes, PrefixEntry{
			Hash:      string(hexBuf[:]),
			EstTokens: est,
			MsgIdx:    i,
		})
	}

	fp.TotalEstTokens = int(cumTextBytes/estBytesPerTextToken) + cumImages*estTokensPerImage
	return fp
}

// FingerprintAnthropicRequest extracts rolling SHA-256 prefix keys and cumulative
// token estimates from an Anthropic /v1/messages JSON body zero-copy directly over
// rawBody. It normalizes Claude Code's rotating x-anthropic-billing-header cch=...;
// token while hashing system without mutating rawBody.
func FingerprintAnthropicRequest(rawBody []byte, sessionIDHeader string) Fingerprint {
	var fp Fingerprint
	trimmed := bytes.TrimSpace(rawBody)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
		return fp
	}

	var (
		systemRaw     []byte
		messagesRaw   []byte
		toolsRaw      []byte
		toolChoiceRaw []byte
	)

	sc := jsonScanner{data: trimmed}
	if !sc.scanObject(func(key, val []byte) bool {
		switch string(key) {
		case "system":
			systemRaw = val
		case "messages":
			messagesRaw = val
		case "tools":
			toolsRaw = val
		case "tool_choice":
			toolChoiceRaw = val
		}
		return true
	}) {
		fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
		return fp
	}

	if len(messagesRaw) == 0 || messagesRaw[0] != '[' {
		fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
		return fp
	}

	var msgs [][]byte
	minPrefixIdx := -1

	msgArr := jsonScanner{data: messagesRaw}
	if !msgArr.scanArray(func(elem []byte) bool {
		idx := len(msgs)
		msgs = append(msgs, elem)
		if minPrefixIdx < 0 {
			role := extractMessageRole(elem)
			if role != "system" && role != "developer" {
				minPrefixIdx = idx
			}
		}
		return true
	}) {
		fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
		return fp
	}

	if len(msgs) == 0 {
		fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
		return fp
	}
	if minPrefixIdx < 0 {
		minPrefixIdx = len(msgs) - 1
	}
	fp.MinPrefixIdx = minPrefixIdx

	h := acquirePrefixHasher()
	defer releasePrefixHasher(h)
	h.writeTaggedString("dom", prefixHashDomainAnthropic)

	if sid := strings.TrimSpace(sessionIDHeader); sid != "" {
		h.writeTaggedString("sid", sid)
	}

	var cumTextBytes int64
	var cumImages int

	if !isEmptyJSONListOrNull(toolsRaw) {
		n := writeTaggedCanonicalToolsJSON(h, "tools", toolsRaw)
		cumTextBytes += int64(n)
	}
	if !isNullOrEmpty(toolChoiceRaw) {
		n := writeTaggedCanonicalJSON(h, "tc", toolChoiceRaw)
		cumTextBytes += int64(n)
	}
	if !isNullOrEmpty(systemRaw) {
		cumTextBytes += hashAnthropicSystemRaw(h, systemRaw)
	}

	for i := 0; i < minPrefixIdx; i++ {
		tb, imgs := hashAnthropicMessageRaw(h, msgs[i])
		cumTextBytes += tb
		cumImages += imgs
	}

	fp.Prefixes = make([]PrefixEntry, 0, len(msgs)-minPrefixIdx)
	var sumBuf [sha256.Size]byte
	var hexBuf [sha256.Size * 2]byte
	for i := minPrefixIdx; i < len(msgs); i++ {
		tb, imgs := hashAnthropicMessageRaw(h, msgs[i])
		cumTextBytes += tb
		cumImages += imgs

		sum := h.sum(sumBuf[:0])
		hex.Encode(hexBuf[:], sum)
		est := int(cumTextBytes/estBytesPerTextToken) + cumImages*estTokensPerImage
		fp.Prefixes = append(fp.Prefixes, PrefixEntry{
			Hash:      string(hexBuf[:]),
			EstTokens: est,
			MsgIdx:    i,
		})
	}

	fp.TotalEstTokens = int(cumTextBytes/estBytesPerTextToken) + cumImages*estTokensPerImage
	return fp
}

// FingerprintResponsesRequest extracts previous_response_id, store flag,
// prompt_cache_key, and rolling SHA-256 prefix keys from an OpenAI /v1/responses
// JSON body zero-copy directly over rawBody.
func FingerprintResponsesRequest(rawBody []byte, sessionIDHeader string) Fingerprint {
	var fp Fingerprint
	trimmed := bytes.TrimSpace(rawBody)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
		return fp
	}

	var (
		prevRespIDRaw   []byte
		storeRaw        []byte
		pckRaw          []byte
		instructionsRaw []byte
		toolsRaw        []byte
		toolChoiceRaw   []byte
		inputRaw        []byte
	)

	sc := jsonScanner{data: trimmed}
	if !sc.scanObject(func(key, val []byte) bool {
		switch string(key) {
		case "previous_response_id":
			prevRespIDRaw = val
		case "store":
			storeRaw = val
		case "prompt_cache_key":
			pckRaw = val
		case "instructions":
			instructionsRaw = val
		case "tools":
			toolsRaw = val
		case "tool_choice":
			toolChoiceRaw = val
		case "input":
			inputRaw = val
		}
		return true
	}) {
		fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
		return fp
	}

	fp.PreviousResponseID = decodeJSONStringSlice(prevRespIDRaw)
	fp.PromptCacheKey = decodeJSONStringSlice(pckRaw)
	if bytes.Equal(bytes.TrimSpace(storeRaw), []byte("false")) {
		fp.StoreDisabled = true
	}

	input := bytes.TrimSpace(inputRaw)
	if len(input) == 0 || bytes.Equal(input, []byte("null")) {
		fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
		return fp
	}

	h := acquirePrefixHasher()
	defer releasePrefixHasher(h)
	h.writeTaggedString("dom", prefixHashDomainResponses)

	if fp.PromptCacheKey != "" {
		h.writeTaggedString("pck", fp.PromptCacheKey)
	}
	if sid := strings.TrimSpace(sessionIDHeader); sid != "" {
		h.writeTaggedString("sid", sid)
	}

	var cumTextBytes int64
	var cumImages int

	if !isEmptyJSONListOrNull(toolsRaw) {
		n := writeTaggedCanonicalToolsJSON(h, "tools", toolsRaw)
		cumTextBytes += int64(n)
	}
	if !isNullOrEmpty(toolChoiceRaw) {
		n := writeTaggedCanonicalJSON(h, "tc", toolChoiceRaw)
		cumTextBytes += int64(n)
	}
	if !isNullOrEmpty(instructionsRaw) {
		cumTextBytes += hashJSONStringSlice(h, "instr", bytes.TrimSpace(instructionsRaw))
	}

	var sumBuf [sha256.Size]byte
	var hexBuf [sha256.Size * 2]byte
	switch input[0] {
	case '"':
		// Hash string shorthand identically to a single user message item so a client
		// using string input on turn 1 and item array on turn 2 preserves prefix affinity.
		h.writeTaggedString("itype", "message")
		h.writeTaggedString("role", "user")
		cumTextBytes += int64(len("user"))
		cumTextBytes += hashJSONStringSlice(h, "cstr", input)

		sum := h.sum(sumBuf[:0])
		hex.Encode(hexBuf[:], sum)
		est := int(cumTextBytes/estBytesPerTextToken) + cumImages*estTokensPerImage
		fp.MinPrefixIdx = 0
		fp.Prefixes = []PrefixEntry{{
			Hash:      string(hexBuf[:]),
			EstTokens: est,
			MsgIdx:    0,
		}}
		fp.TotalEstTokens = est
		return fp

	case '{':
		tb, imgs := hashResponsesItemRaw(h, input)
		cumTextBytes += tb
		cumImages += imgs
		sum := h.sum(sumBuf[:0])
		hex.Encode(hexBuf[:], sum)
		est := int(cumTextBytes/estBytesPerTextToken) + cumImages*estTokensPerImage
		fp.MinPrefixIdx = 0
		fp.Prefixes = []PrefixEntry{{
			Hash:      string(hexBuf[:]),
			EstTokens: est,
			MsgIdx:    0,
		}}
		fp.TotalEstTokens = est
		return fp

	case '[':
		var items [][]byte
		minPrefixIdx := -1

		arrSc := jsonScanner{data: input}
		if !arrSc.scanArray(func(elem []byte) bool {
			idx := len(items)
			items = append(items, elem)
			if minPrefixIdx < 0 {
				if !isResponsesSystemItem(elem) {
					minPrefixIdx = idx
				}
			}
			return true
		}) {
			fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
			return fp
		}

		if len(items) == 0 {
			fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
			return fp
		}
		if minPrefixIdx < 0 {
			minPrefixIdx = len(items) - 1
		}
		fp.MinPrefixIdx = minPrefixIdx

		for i := 0; i < minPrefixIdx; i++ {
			tb, imgs := hashResponsesItemRaw(h, items[i])
			cumTextBytes += tb
			cumImages += imgs
		}

		fp.Prefixes = make([]PrefixEntry, 0, len(items)-minPrefixIdx)
		for i := minPrefixIdx; i < len(items); i++ {
			tb, imgs := hashResponsesItemRaw(h, items[i])
			cumTextBytes += tb
			cumImages += imgs

			sum := h.sum(sumBuf[:0])
			hex.Encode(hexBuf[:], sum)
			est := int(cumTextBytes/estBytesPerTextToken) + cumImages*estTokensPerImage
			fp.Prefixes = append(fp.Prefixes, PrefixEntry{
				Hash:      string(hexBuf[:]),
				EstTokens: est,
				MsgIdx:    i,
			})
		}

		fp.TotalEstTokens = int(cumTextBytes/estBytesPerTextToken) + cumImages*estTokensPerImage
		return fp

	default:
		fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
		return fp
	}
}

// extractPreviousResponseID extracts only top-level previous_response_id zero-copy.
func extractPreviousResponseID(rawBody []byte) string {
	trimmed := bytes.TrimSpace(rawBody)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return ""
	}
	var out string
	sc := jsonScanner{data: trimmed}
	sc.scanObject(func(key, val []byte) bool {
		if string(key) == "previous_response_id" {
			out = decodeJSONStringSlice(val)
			return false
		}
		return true
	})
	return out
}

func isHexByte(c byte) bool {
	return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')
}

// normalizeAnthropicBillingHeader masks the rotating Claude Code cache-buster
// ("x-anthropic-billing-header: ... cch=<hex>;") to "cch=fffff;" matching
// llama.cpp normalize_anthropic_billing_header without mutating rawBody.
func normalizeAnthropicBillingHeader(s string) string {
	const prefix = "x-anthropic-billing-header:"
	idxPrefix := strings.Index(s, prefix)
	if idxPrefix < 0 {
		return s
	}
	if idxPrefix > 0 && s[idxPrefix-1] != '\n' && s[idxPrefix-1] != '\r' {
		return s
	}
	searchFrom := idxPrefix + len(prefix)
	lineEnd := len(s)
	if nl := strings.IndexByte(s[searchFrom:], '\n'); nl >= 0 {
		lineEnd = searchFrom + nl
	}
	relCch := strings.Index(s[searchFrom:lineEnd], "cch=")
	if relCch < 0 {
		return s
	}
	valStart := searchFrom + relCch + len("cch=")
	valEnd := valStart
	for valEnd < lineEnd && isHexByte(s[valEnd]) {
		valEnd++
	}
	if valEnd > valStart && valEnd < lineEnd && s[valEnd] == ';' {
		return s[:valStart] + "fffff" + s[valEnd:]
	}
	return s
}

func writeNormalizedBillingHeaderBytes(h *prefixHasher, tag string, b []byte) int64 {
	const prefix = "x-anthropic-billing-header:"
	idxPrefix := bytes.Index(b, []byte(prefix))
	if idxPrefix >= 0 && (idxPrefix == 0 || b[idxPrefix-1] == '\n' || b[idxPrefix-1] == '\r') {
		searchFrom := idxPrefix + len(prefix)
		lineEnd := len(b)
		if nl := bytes.IndexByte(b[searchFrom:], '\n'); nl >= 0 {
			lineEnd = searchFrom + nl
		}
		if relCch := bytes.Index(b[searchFrom:lineEnd], []byte("cch=")); relCch >= 0 {
			valStart := searchFrom + relCch + len("cch=")
			valEnd := valStart
			for valEnd < lineEnd && isHexByte(b[valEnd]) {
				valEnd++
			}
			if valEnd > valStart && valEnd < lineEnd && b[valEnd] == ';' {
				normLen := valStart + len("fffff") + (len(b) - valEnd)
				h.writeTagLen(tag, uint64(normLen))
				h.writeBytes(b[:valStart])
				h.writeString("fffff")
				h.writeBytes(b[valEnd:])
				h.writeByte(0)
				return int64(normLen)
			}
		}
	}
	h.writeTaggedBytes(tag, b)
	return int64(len(b))
}

func hashAnthropicSystemText(h *prefixHasher, tag string, raw []byte) int64 {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) >= 2 && trimmed[0] == '"' && trimmed[len(trimmed)-1] == '"' {
		inner := trimmed[1 : len(trimmed)-1]
		hasBillingHint := bytes.Contains(inner, []byte("x-anthropic-billing-header:")) ||
			bytes.Contains(inner, []byte(`\u`))
		if !hasBillingHint {
			return hashJSONStringSlice(h, tag, trimmed)
		}
		if bytes.IndexByte(inner, '\\') < 0 {
			return writeNormalizedBillingHeaderBytes(h, tag, inner)
		}
		if len(inner) <= len(h.scratch) {
			if n, ok := unescapeJSONStringToBuf(h.scratch[:], inner); ok {
				return writeNormalizedBillingHeaderBytes(h, tag, h.scratch[:n])
			}
		}
		s := decodeJSONStringSlice(trimmed)
		norm := normalizeAnthropicBillingHeader(s)
		h.writeTaggedString(tag, norm)
		return int64(len(norm))
	}
	h.writeTaggedBytes(tag, trimmed)
	return int64(len(trimmed))
}

func hashAnthropicSystemRaw(h *prefixHasher, systemRaw []byte) int64 {
	trimmed := bytes.TrimSpace(systemRaw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return 0
	}
	switch trimmed[0] {
	case '"':
		return hashAnthropicSystemText(h, "systxt", trimmed)
	case '[':
		var textBytes int64
		arrSc := jsonScanner{data: trimmed}
		if arrSc.scanArray(func(elem []byte) bool {
			et := bytes.TrimSpace(elem)
			if len(et) == 0 {
				return true
			}
			if et[0] == '"' {
				textBytes += hashAnthropicSystemText(h, "systxt", et)
				return true
			}
			if et[0] == '{' {
				var typeRaw, textRaw []byte
				sc := jsonScanner{data: et}
				if sc.scanObject(func(key, val []byte) bool {
					switch string(key) {
					case "type":
						typeRaw = val
					case "text":
						textRaw = val
					}
					return true
				}) {
					ptype := decodeJSONStringSlice(typeRaw)
					if ptype == "" || ptype == "text" {
						textBytes += hashAnthropicSystemText(h, "systxt", textRaw)
						return true
					}
				}
			}
			textBytes += int64(writeTaggedCanonicalJSON(h, "sysblk", et))
			return true
		}) {
			return textBytes
		}
	}
	return int64(writeTaggedCanonicalJSON(h, "sysraw", trimmed))
}

func hashAnthropicMessageRaw(h *prefixHasher, rawMsg []byte) (int64, int) {
	trimmed := bytes.TrimSpace(rawMsg)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		n := writeTaggedCanonicalJSON(h, "mraw", trimmed)
		return int64(n), 0
	}

	var (
		roleRaw    []byte
		contentRaw []byte
	)
	sc := jsonScanner{data: trimmed}
	if !sc.scanObject(func(key, val []byte) bool {
		switch string(key) {
		case "role":
			roleRaw = val
		case "content":
			contentRaw = val
		}
		return true
	}) {
		n := writeTaggedCanonicalJSON(h, "mraw", trimmed)
		return int64(n), 0
	}

	var textBytes int64
	var images int

	role := decodeLowerTrimmedRole(roleRaw)
	h.writeTaggedString("role", role)
	textBytes += int64(len(role))

	content := bytes.TrimSpace(contentRaw)
	switch {
	case len(content) == 0 || bytes.Equal(content, []byte("null")):
		h.writeTaggedBytes("cnull", nil)
	case content[0] == '"':
		textBytes += hashJSONStringSlice(h, "cstr", content)
	case content[0] == '[':
		h.writeTaggedString("carr", "start")
		arrSc := jsonScanner{data: content}
		if arrSc.scanArray(func(elem []byte) bool {
			tb, imgs := hashAnthropicContentPartRaw(h, elem)
			textBytes += tb
			images += imgs
			return true
		}) {
			h.writeTaggedString("carr", "end")
		} else {
			h.writeTaggedBytes("craw", content)
			textBytes += int64(len(content))
		}
	default:
		n := writeTaggedCanonicalJSON(h, "cjson", content)
		textBytes += int64(n)
	}

	return textBytes, images
}

func hashAnthropicContentPartRaw(h *prefixHasher, rawPart []byte) (int64, int) {
	trimmed := bytes.TrimSpace(rawPart)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		n := writeTaggedCanonicalJSON(h, "part", trimmed)
		return int64(n), 0
	}

	var (
		typeRaw      []byte
		textRaw      []byte
		thinkingRaw  []byte
		imageURLRaw  []byte
		imageRaw     []byte
		urlRaw       []byte
		sourceRaw    []byte
		idRaw        []byte
		nameRaw      []byte
		inputRaw     []byte
		toolUseIDRaw []byte
		isErrorRaw   []byte
		contentRaw   []byte
	)
	sc := jsonScanner{data: trimmed}
	if !sc.scanObject(func(key, val []byte) bool {
		switch string(key) {
		case "type":
			typeRaw = val
		case "text":
			textRaw = val
		case "thinking":
			thinkingRaw = val
		case "image_url":
			imageURLRaw = val
		case "image":
			imageRaw = val
		case "url":
			urlRaw = val
		case "source":
			sourceRaw = val
		case "id":
			idRaw = val
		case "name":
			nameRaw = val
		case "input":
			inputRaw = val
		case "tool_use_id":
			toolUseIDRaw = val
		case "is_error":
			isErrorRaw = val
		case "content":
			contentRaw = val
		}
		return true
	}) {
		n := writeTaggedCanonicalJSON(h, "part", trimmed)
		return int64(n), 0
	}

	ptype := decodeCommonToken(typeRaw)
	switch ptype {
	case "text":
		h.writeTaggedString("ptype", "text")
		return hashJSONStringSlice(h, "ptext", bytes.TrimSpace(textRaw)), 0

	case "thinking":
		h.writeTaggedString("ptype", "thinking")
		return hashJSONStringSlice(h, "pthink", bytes.TrimSpace(thinkingRaw)), 0

	case "image", "image_url", "input_image":
		h.writeTaggedString("pimg", ptype)
		hashImageFieldsRaw(h, imageURLRaw, imageRaw, urlRaw, sourceRaw)
		return 0, 1

	case "tool_use":
		h.writeTaggedString("ptype", "tool_use")
		var tb int64
		tb += hashOptionalJSONStringSlice(h, "tuid", idRaw)
		tb += hashOptionalJSONStringSlice(h, "tuname", nameRaw)
		if !isNullOrEmpty(inputRaw) {
			tb += int64(writeTaggedCanonicalJSON(h, "tuin", inputRaw))
		}
		return tb, 0

	case "tool_result":
		h.writeTaggedString("ptype", "tool_result")
		var tb int64
		var imgs int
		tb += hashOptionalJSONStringSlice(h, "trid", toolUseIDRaw)
		if bytes.Equal(bytes.TrimSpace(isErrorRaw), []byte("true")) {
			h.writeTaggedString("trerr", "1")
		}
		ct := bytes.TrimSpace(contentRaw)
		switch {
		case len(ct) == 0 || bytes.Equal(ct, []byte("null")):
			h.writeTaggedBytes("trnull", nil)
		case ct[0] == '"':
			tb += hashJSONStringSlice(h, "trstr", ct)
		case ct[0] == '[':
			h.writeTaggedString("trarr", "start")
			arrSc := jsonScanner{data: ct}
			if arrSc.scanArray(func(elem []byte) bool {
				etb, eimgs := hashAnthropicContentPartRaw(h, elem)
				tb += etb
				imgs += eimgs
				return true
			}) {
				h.writeTaggedString("trarr", "end")
			} else {
				h.writeTaggedBytes("trraw", ct)
				tb += int64(len(ct))
			}
		default:
			tb += int64(writeTaggedCanonicalJSON(h, "trjson", ct))
		}
		return tb, imgs

	default:
		n := writeTaggedCanonicalJSON(h, "part", trimmed)
		return int64(n), 0
	}
}

func isResponsesSystemItem(rawItem []byte) bool {
	trimmed := bytes.TrimSpace(rawItem)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return false
	}
	var itype, role string
	sc := jsonScanner{data: trimmed}
	sc.scanObject(func(key, val []byte) bool {
		switch string(key) {
		case "type":
			itype = decodeCommonToken(val)
		case "role":
			role = decodeLowerTrimmedRole(val)
		}
		return true
	})
	return (itype == "" || itype == "message") && (role == "system" || role == "developer")
}

func hashResponsesItemRaw(h *prefixHasher, rawItem []byte) (int64, int) {
	trimmed := bytes.TrimSpace(rawItem)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		n := writeTaggedCanonicalJSON(h, "item", trimmed)
		return int64(n), 0
	}

	var (
		typeRaw      []byte
		roleRaw      []byte
		contentRaw   []byte
		callIDRaw    []byte
		nameRaw      []byte
		argumentsRaw []byte
		outputRaw    []byte
		summaryRaw   []byte
		idRaw        []byte
		imageURLRaw  []byte
		imageRaw     []byte
		urlRaw       []byte
		sourceRaw    []byte
		detailRaw    []byte
	)
	sc := jsonScanner{data: trimmed}
	if !sc.scanObject(func(key, val []byte) bool {
		switch string(key) {
		case "type":
			typeRaw = val
		case "role":
			roleRaw = val
		case "content":
			contentRaw = val
		case "call_id":
			callIDRaw = val
		case "name":
			nameRaw = val
		case "arguments":
			argumentsRaw = val
		case "output":
			outputRaw = val
		case "summary":
			summaryRaw = val
		case "id":
			idRaw = val
		case "image_url":
			imageURLRaw = val
		case "image":
			imageRaw = val
		case "url":
			urlRaw = val
		case "source":
			sourceRaw = val
		case "detail":
			detailRaw = val
		}
		return true
	}) {
		n := writeTaggedCanonicalJSON(h, "item", trimmed)
		return int64(n), 0
	}

	itype := decodeCommonToken(typeRaw)
	switch itype {
	case "", "message":
		h.writeTaggedString("itype", "message")
		var tb int64
		var imgs int
		role := decodeLowerTrimmedRole(roleRaw)
		h.writeTaggedString("role", role)
		tb += int64(len(role))

		content := bytes.TrimSpace(contentRaw)
		switch {
		case len(content) == 0 || bytes.Equal(content, []byte("null")):
			h.writeTaggedBytes("cnull", nil)
		case content[0] == '"':
			tb += hashJSONStringSlice(h, "cstr", content)
		case content[0] == '[':
			h.writeTaggedString("carr", "start")
			arrSc := jsonScanner{data: content}
			if arrSc.scanArray(func(elem []byte) bool {
				etb, eimgs := hashResponsesContentPartRaw(h, elem)
				tb += etb
				imgs += eimgs
				return true
			}) {
				h.writeTaggedString("carr", "end")
			} else {
				h.writeTaggedBytes("craw", content)
				tb += int64(len(content))
			}
		default:
			tb += int64(writeTaggedCanonicalJSON(h, "cjson", content))
		}
		return tb, imgs

	case "function_call":
		h.writeTaggedString("itype", "function_call")
		var tb int64
		tb += hashOptionalJSONStringSlice(h, "cid", callIDRaw)
		tb += hashOptionalJSONStringSlice(h, "fname", nameRaw)
		args := bytes.TrimSpace(argumentsRaw)
		if len(args) > 0 && args[0] == '"' {
			tb += hashJSONStringSlice(h, "fargs", args)
		} else if !isNullOrEmpty(args) {
			tb += int64(writeTaggedCanonicalJSON(h, "fargs", args))
		}
		return tb, 0

	case "function_call_output":
		h.writeTaggedString("itype", "function_call_output")
		var tb int64
		var imgs int
		tb += hashOptionalJSONStringSlice(h, "cid", callIDRaw)
		out := bytes.TrimSpace(outputRaw)
		switch {
		case len(out) == 0 || bytes.Equal(out, []byte("null")):
			h.writeTaggedBytes("fout_null", nil)
		case out[0] == '"':
			tb += hashJSONStringSlice(h, "fout_s", out)
		case out[0] == '[':
			h.writeTaggedString("fout_a", "start")
			arrSc := jsonScanner{data: out}
			if arrSc.scanArray(func(elem []byte) bool {
				etb, eimgs := hashResponsesContentPartRaw(h, elem)
				tb += etb
				imgs += eimgs
				return true
			}) {
				h.writeTaggedString("fout_a", "end")
			} else {
				h.writeTaggedBytes("fout_raw", out)
				tb += int64(len(out))
			}
		default:
			tb += int64(writeTaggedCanonicalJSON(h, "fout_j", out))
		}
		return tb, imgs

	case "reasoning":
		h.writeTaggedString("itype", "reasoning")
		var tb int64
		var imgs int
		hashedAny := false
		if ct := bytes.TrimSpace(contentRaw); len(ct) > 0 && ct[0] == '[' {
			h.writeTaggedString("rcarr", "start")
			arrSc := jsonScanner{data: ct}
			if arrSc.scanArray(func(elem []byte) bool {
				etb, eimgs := hashResponsesContentPartRaw(h, elem)
				tb += etb
				imgs += eimgs
				return true
			}) {
				h.writeTaggedString("rcarr", "end")
				hashedAny = true
			}
		}
		if sm := bytes.TrimSpace(summaryRaw); len(sm) > 0 && sm[0] == '[' {
			h.writeTaggedString("rsarr", "start")
			arrSc := jsonScanner{data: sm}
			if arrSc.scanArray(func(elem []byte) bool {
				etb, eimgs := hashResponsesContentPartRaw(h, elem)
				tb += etb
				imgs += eimgs
				return true
			}) {
				h.writeTaggedString("rsarr", "end")
				hashedAny = true
			}
		}
		if !hashedAny {
			tb += int64(writeTaggedCanonicalJSON(h, "rraw", trimmed))
		}
		return tb, imgs

	case "item_reference":
		h.writeTaggedString("itype", "item_reference")
		id := decodeJSONStringSlice(idRaw)
		h.writeTaggedString("refid", id)
		return int64(len(id)), 0

	case "input_image", "image_url", "image":
		h.writeTaggedString("pimg", itype)
		hashImageFieldsRaw(h, imageURLRaw, imageRaw, urlRaw, sourceRaw)
		hashOptionalJSONStringSlice(h, "pdet", detailRaw)
		return 0, 1

	default:
		n := writeTaggedCanonicalJSON(h, "item", trimmed)
		return int64(n), 0
	}
}

func hashResponsesContentPartRaw(h *prefixHasher, rawPart []byte) (int64, int) {
	trimmed := bytes.TrimSpace(rawPart)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		n := writeTaggedCanonicalJSON(h, "part", trimmed)
		return int64(n), 0
	}

	var (
		typeRaw     []byte
		textRaw     []byte
		refusalRaw  []byte
		imageURLRaw []byte
		imageRaw    []byte
		urlRaw      []byte
		sourceRaw   []byte
		detailRaw   []byte
	)
	sc := jsonScanner{data: trimmed}
	if !sc.scanObject(func(key, val []byte) bool {
		switch string(key) {
		case "type":
			typeRaw = val
		case "text":
			textRaw = val
		case "refusal":
			refusalRaw = val
		case "image_url":
			imageURLRaw = val
		case "image":
			imageRaw = val
		case "url":
			urlRaw = val
		case "source":
			sourceRaw = val
		case "detail":
			detailRaw = val
		}
		return true
	}) {
		n := writeTaggedCanonicalJSON(h, "part", trimmed)
		return int64(n), 0
	}

	ptype := decodeCommonToken(typeRaw)
	switch ptype {
	case "text", "input_text", "output_text", "reasoning_text", "summary_text":
		h.writeTaggedString("ptype", ptype)
		return hashJSONStringSlice(h, "ptext", bytes.TrimSpace(textRaw)), 0
	case "refusal":
		h.writeTaggedString("ptype", "refusal")
		if !isNullOrEmpty(refusalRaw) {
			return hashJSONStringSlice(h, "pref", bytes.TrimSpace(refusalRaw)), 0
		}
		return hashJSONStringSlice(h, "pref", bytes.TrimSpace(textRaw)), 0
	case "input_image", "image_url", "image":
		h.writeTaggedString("pimg", ptype)
		hashImageFieldsRaw(h, imageURLRaw, imageRaw, urlRaw, sourceRaw)
		hashOptionalJSONStringSlice(h, "pdet", detailRaw)
		return 0, 1
	default:
		n := writeTaggedCanonicalJSON(h, "part", trimmed)
		return int64(n), 0
	}
}

func extractMessageRole(rawMsg []byte) string {
	if len(rawMsg) == 0 || rawMsg[0] != '{' {
		return ""
	}
	var role string
	sc := jsonScanner{data: rawMsg}
	sc.scanObject(func(key, val []byte) bool {
		if len(key) == 4 && string(key) == "role" {
			role = decodeLowerTrimmedRole(val)
			return false
		}
		return true
	})
	return role
}

func hashMessageRaw(h *prefixHasher, rawMsg []byte) (int64, int) {
	if len(rawMsg) == 0 || rawMsg[0] != '{' {
		n := writeTaggedCanonicalJSON(h, "mraw", rawMsg)
		return int64(n), 0
	}

	var (
		roleRaw       []byte
		nameRaw       []byte
		toolCallIDRaw []byte
		contentRaw    []byte
		toolCallsRaw  []byte
	)
	sc := jsonScanner{data: rawMsg}
	if !sc.scanObject(func(key, val []byte) bool {
		switch string(key) {
		case "role":
			roleRaw = val
		case "name":
			nameRaw = val
		case "tool_call_id":
			toolCallIDRaw = val
		case "content":
			contentRaw = val
		case "tool_calls":
			toolCallsRaw = val
		}
		return true
	}) {
		n := writeTaggedCanonicalJSON(h, "mraw", rawMsg)
		return int64(n), 0
	}

	var textBytes int64
	var images int

	role := decodeLowerTrimmedRole(roleRaw)
	h.writeTaggedString("role", role)
	textBytes += int64(len(role))

	textBytes += hashOptionalJSONStringSlice(h, "name", nameRaw)
	textBytes += hashOptionalJSONStringSlice(h, "tcid", toolCallIDRaw)

	content := bytes.TrimSpace(contentRaw)
	switch {
	case len(content) == 0 || bytes.Equal(content, []byte("null")):
		h.writeTaggedBytes("cnull", nil)
	case content[0] == '"':
		textBytes += hashJSONStringSlice(h, "cstr", content)
	case content[0] == '[':
		h.writeTaggedString("carr", "start")
		arrSc := jsonScanner{data: content}
		if arrSc.scanArray(func(elem []byte) bool {
			tb, imgs := hashContentPartRaw(h, elem)
			textBytes += tb
			images += imgs
			return true
		}) {
			h.writeTaggedString("carr", "end")
		} else {
			h.writeTaggedBytes("craw", content)
			textBytes += int64(len(content))
		}
	default:
		n := writeTaggedCanonicalJSON(h, "cjson", content)
		textBytes += int64(n)
	}

	if !isEmptyJSONListOrNull(toolCallsRaw) {
		n := writeTaggedCanonicalJSON(h, "tcalls", toolCallsRaw)
		textBytes += int64(n)
	}

	if role == "" && len(content) == 0 && len(nameRaw) == 0 && len(toolCallIDRaw) == 0 && len(toolCallsRaw) == 0 {
		n := writeTaggedCanonicalJSON(h, "mraw", rawMsg)
		textBytes += int64(n)
	}

	return textBytes, images
}

func hashContentPartRaw(h *prefixHasher, rawPart []byte) (int64, int) {
	trimmed := bytes.TrimSpace(rawPart)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		n := writeTaggedCanonicalJSON(h, "part", trimmed)
		return int64(n), 0
	}

	var (
		typeRaw     []byte
		textRaw     []byte
		imageURLRaw []byte
		imageRaw    []byte
		urlRaw      []byte
		sourceRaw   []byte
	)
	sc := jsonScanner{data: trimmed}
	if !sc.scanObject(func(key, val []byte) bool {
		switch string(key) {
		case "type":
			typeRaw = val
		case "text":
			textRaw = val
		case "image_url":
			imageURLRaw = val
		case "image":
			imageRaw = val
		case "url":
			urlRaw = val
		case "source":
			sourceRaw = val
		}
		return true
	}) {
		n := writeTaggedCanonicalJSON(h, "part", trimmed)
		return int64(n), 0
	}

	ptype := decodeCommonToken(typeRaw)
	switch ptype {
	case "text", "input_text":
		h.writeTaggedString("ptype", ptype)
		tb := hashJSONStringSlice(h, "ptext", bytes.TrimSpace(textRaw))
		return tb, 0
	case "image_url", "input_image", "image":
		h.writeTaggedString("pimg", ptype)
		hashImageFieldsRaw(h, imageURLRaw, imageRaw, urlRaw, sourceRaw)
		return 0, 1
	default:
		n := writeTaggedCanonicalJSON(h, "part", trimmed)
		return int64(n), 0
	}
}

// hashImageFieldsRaw hashes image URL or base64 slices directly from rawBody
// with zero heap copies and zero base64 decoding.
func hashImageFieldsRaw(h *prefixHasher, imageURLRaw, imageRaw, urlRaw, sourceRaw []byte) {
	if raw := bytes.TrimSpace(imageURLRaw); len(raw) > 0 && !bytes.Equal(raw, []byte("null")) {
		if raw[0] == '{' {
			var uRaw, detRaw []byte
			sc := jsonScanner{data: raw}
			if sc.scanObject(func(key, val []byte) bool {
				switch string(key) {
				case "url":
					uRaw = val
				case "detail":
					detRaw = val
				}
				return true
			}) {
				h.writeTaggedBytes("iurl", bytes.TrimSpace(uRaw))
				hashOptionalJSONStringSlice(h, "idet", detRaw)
				return
			}
		}
		h.writeTaggedBytes("iurl", raw)
		return
	}
	if raw := bytes.TrimSpace(imageRaw); len(raw) > 0 && !bytes.Equal(raw, []byte("null")) {
		h.writeTaggedBytes("iimg", raw)
		return
	}
	if raw := bytes.TrimSpace(urlRaw); len(raw) > 0 && !bytes.Equal(raw, []byte("null")) {
		h.writeTaggedBytes("iurl2", raw)
		return
	}
	if raw := bytes.TrimSpace(sourceRaw); len(raw) > 0 && !bytes.Equal(raw, []byte("null")) {
		if raw[0] == '{' {
			var sTypeRaw, sMimeRaw, sDataRaw, sURLRaw []byte
			sc := jsonScanner{data: raw}
			if sc.scanObject(func(key, val []byte) bool {
				switch string(key) {
				case "type":
					sTypeRaw = val
				case "media_type":
					sMimeRaw = val
				case "data":
					sDataRaw = val
				case "url":
					sURLRaw = val
				}
				return true
			}) {
				h.writeTaggedString("stype", decodeCommonToken(sTypeRaw))
				hashOptionalJSONStringSlice(h, "smime", sMimeRaw)
				if d := bytes.TrimSpace(sDataRaw); len(d) > 0 {
					h.writeTaggedBytes("sdata", d)
				}
				if u := bytes.TrimSpace(sURLRaw); len(u) > 0 {
					h.writeTaggedBytes("surl", u)
				}
				return
			}
		}
		h.writeTaggedBytes("isrc", raw)
	}
}

func parseHex4(b []byte) (rune, bool) {
	var v rune
	for k := 0; k < 4; k++ {
		c := b[k]
		v <<= 4
		switch {
		case c >= '0' && c <= '9':
			v |= rune(c - '0')
		case c >= 'a' && c <= 'f':
			v |= rune(c - 'a' + 10)
		case c >= 'A' && c <= 'F':
			v |= rune(c - 'A' + 10)
		default:
			return 0, false
		}
	}
	return v, true
}

// decodeJSONEscape decodes one JSON string escape starting at inner[i] == '\\',
// matching encoding/json.Unmarshal bit-for-bit (including UTF-16 surrogate pairs
// and U+FFFD replacement of lone surrogates).
func decodeJSONEscape(inner []byte, i int) (rune, int, bool) {
	if i+1 >= len(inner) {
		return 0, i, false
	}
	switch inner[i+1] {
	case '"':
		return '"', i + 2, true
	case '\\':
		return '\\', i + 2, true
	case '/':
		return '/', i + 2, true
	case 'b':
		return '\b', i + 2, true
	case 'f':
		return '\f', i + 2, true
	case 'n':
		return '\n', i + 2, true
	case 'r':
		return '\r', i + 2, true
	case 't':
		return '\t', i + 2, true
	case 'u':
		if i+6 > len(inner) {
			return 0, i, false
		}
		r1, ok := parseHex4(inner[i+2 : i+6])
		if !ok {
			return 0, i, false
		}
		next := i + 6
		if utf16.IsSurrogate(r1) {
			if r1 >= 0xD800 && r1 <= 0xDBFF && next+6 <= len(inner) && inner[next] == '\\' && inner[next+1] == 'u' {
				if r2, ok2 := parseHex4(inner[next+2 : next+6]); ok2 && r2 >= 0xDC00 && r2 <= 0xDFFF {
					return utf16.DecodeRune(r1, r2), next + 6, true
				}
			}
			return utf8.RuneError, next, true
		}
		return r1, next, true
	default:
		return 0, i, false
	}
}

func unescapeJSONStringToBuf(dst, inner []byte) (int, bool) {
	out := 0
	i := 0
	n := len(inner)
	for i < n {
		start := i
		for i < n {
			b := inner[i]
			if b < 0x20 || b >= 0x80 || b == '\\' || b == '"' {
				break
			}
			i++
		}
		if i > start {
			out += copy(dst[out:], inner[start:i])
			if i >= n {
				break
			}
		}
		b := inner[i]
		if b == '\\' {
			r, next, ok := decodeJSONEscape(inner, i)
			if !ok {
				return 0, false
			}
			if r < utf8.RuneSelf {
				dst[out] = byte(r)
				out++
			} else {
				out += utf8.EncodeRune(dst[out:], r)
			}
			i = next
			continue
		}
		if b >= 0x80 {
			r, size := utf8.DecodeRune(inner[i:])
			if r == utf8.RuneError && size == 1 {
				return 0, false
			}
			out += copy(dst[out:], inner[i:i+size])
			i += size
			continue
		}
		return 0, false
	}
	return out, true
}

func measureUnescapedJSONString(inner []byte) (int, bool) {
	out := 0
	i := 0
	n := len(inner)
	for i < n {
		start := i
		for i < n {
			b := inner[i]
			if b < 0x20 || b >= 0x80 || b == '\\' || b == '"' {
				break
			}
			i++
		}
		out += i - start
		if i >= n {
			break
		}
		b := inner[i]
		if b == '\\' {
			r, next, ok := decodeJSONEscape(inner, i)
			if !ok {
				return 0, false
			}
			if r < utf8.RuneSelf {
				out++
			} else {
				out += utf8.RuneLen(r)
			}
			i = next
			continue
		}
		if b >= 0x80 {
			r, size := utf8.DecodeRune(inner[i:])
			if r == utf8.RuneError && size == 1 {
				return 0, false
			}
			out += size
			i += size
			continue
		}
		return 0, false
	}
	return out, true
}

func streamUnescapeJSONString(h *prefixHasher, inner []byte) {
	var runeBuf [utf8.UTFMax]byte
	i := 0
	n := len(inner)
	for i < n {
		start := i
		for i < n {
			b := inner[i]
			if b < 0x20 || b >= 0x80 || b == '\\' || b == '"' {
				break
			}
			i++
		}
		if i > start {
			h.writeBytes(inner[start:i])
			if i >= n {
				break
			}
		}
		b := inner[i]
		if b == '\\' {
			r, next, _ := decodeJSONEscape(inner, i)
			if r < utf8.RuneSelf {
				h.writeByte(byte(r))
			} else {
				k := utf8.EncodeRune(runeBuf[:], r)
				h.writeBytes(runeBuf[:k])
			}
			i = next
			continue
		}
		_, size := utf8.DecodeRune(inner[i:])
		h.writeBytes(inner[i : i+size])
		i += size
	}
}

// hashJSONStringSlice streams a JSON string literal into h with zero heap
// allocations (1-pass into scratch for <=4 KiB, 2-pass streaming for larger
// strings), matching json.Unmarshal bit-for-bit and falling back to
// json.Unmarshal only on malformed input or invalid UTF-8 sequences.
func hashJSONStringSlice(h *prefixHasher, tag string, raw []byte) int64 {
	if len(raw) >= 2 && raw[0] == '"' && raw[len(raw)-1] == '"' {
		inner := raw[1 : len(raw)-1]
		if bytes.IndexByte(inner, '\\') < 0 {
			h.writeTaggedBytes(tag, inner)
			return int64(len(inner))
		}
		if len(inner) <= len(h.scratch) {
			if n, ok := unescapeJSONStringToBuf(h.scratch[:], inner); ok {
				h.writeTaggedBytes(tag, h.scratch[:n])
				return int64(n)
			}
		} else if unescLen, ok := measureUnescapedJSONString(inner); ok {
			h.writeTagLen(tag, uint64(unescLen))
			streamUnescapeJSONString(h, inner)
			h.writeByte(0)
			return int64(unescLen)
		}
		var s string
		if err := json.Unmarshal(raw, &s); err == nil {
			h.writeTaggedString(tag, s)
			return int64(len(s))
		}
	}
	h.writeTaggedBytes(tag, raw)
	return int64(len(raw))
}

func hashOptionalJSONStringSlice(h *prefixHasher, tag string, raw []byte) int64 {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) < 2 || trimmed[0] != '"' || trimmed[len(trimmed)-1] != '"' {
		return 0
	}
	inner := trimmed[1 : len(trimmed)-1]
	if len(inner) == 0 {
		return 0
	}
	if bytes.IndexByte(inner, '\\') < 0 {
		h.writeTaggedBytes(tag, inner)
		return int64(len(inner))
	}
	if s := decodeJSONStringSlice(trimmed); s != "" {
		h.writeTaggedString(tag, s)
		return int64(len(s))
	}
	return 0
}

func decodeLowerTrimmedRole(raw []byte) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) >= 2 && trimmed[0] == '"' && trimmed[len(trimmed)-1] == '"' {
		switch string(trimmed[1 : len(trimmed)-1]) {
		case "user":
			return "user"
		case "assistant":
			return "assistant"
		case "tool":
			return "tool"
		case "system":
			return "system"
		case "developer":
			return "developer"
		}
	}
	return strings.ToLower(strings.TrimSpace(decodeJSONStringSlice(trimmed)))
}

func decodeCommonToken(raw []byte) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) >= 2 && trimmed[0] == '"' && trimmed[len(trimmed)-1] == '"' {
		switch string(trimmed[1 : len(trimmed)-1]) {
		case "":
			return ""
		case "text":
			return "text"
		case "input_text":
			return "input_text"
		case "output_text":
			return "output_text"
		case "reasoning_text":
			return "reasoning_text"
		case "summary_text":
			return "summary_text"
		case "thinking":
			return "thinking"
		case "image":
			return "image"
		case "image_url":
			return "image_url"
		case "input_image":
			return "input_image"
		case "tool_use":
			return "tool_use"
		case "tool_result":
			return "tool_result"
		case "message":
			return "message"
		case "function_call":
			return "function_call"
		case "function_call_output":
			return "function_call_output"
		case "reasoning":
			return "reasoning"
		case "item_reference":
			return "item_reference"
		case "refusal":
			return "refusal"
		case "base64":
			return "base64"
		case "url":
			return "url"
		}
	}
	return decodeJSONStringSlice(trimmed)
}

func decodeJSONStringSlice(raw []byte) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) < 2 || trimmed[0] != '"' || trimmed[len(trimmed)-1] != '"' {
		return ""
	}
	inner := trimmed[1 : len(trimmed)-1]
	if bytes.IndexByte(inner, '\\') < 0 {
		return string(inner)
	}
	var s string
	if err := json.Unmarshal(trimmed, &s); err != nil {
		return ""
	}
	return s
}

func isNullOrEmpty(raw []byte) bool {
	t := bytes.TrimSpace(raw)
	return len(t) == 0 || bytes.Equal(t, []byte("null"))
}

func isNonNullJSON(raw []byte) bool {
	return !isNullOrEmpty(raw)
}

func isEmptyJSONListOrNull(raw []byte) bool {
	t := bytes.TrimSpace(raw)
	if len(t) == 0 || bytes.Equal(t, []byte("null")) {
		return true
	}
	if len(t) >= 2 && t[0] == '[' && t[len(t)-1] == ']' {
		return len(bytes.TrimSpace(t[1:len(t)-1])) == 0
	}
	return false
}

// jsonScanner walks RFC 8259 JSON in-place over data returning zero-copy subslices.
type jsonScanner struct {
	data []byte
	pos  int
}

func (s *jsonScanner) skipWS() {
	for s.pos < len(s.data) {
		switch s.data[s.pos] {
		case ' ', '\t', '\r', '\n':
			s.pos++
		default:
			return
		}
	}
}

// scanObject parses a JSON object starting at s.pos and invokes fn(unescapedOrRawKey, rawValSlice)
// for each member. If fn returns false, scanning stops early and returns true.
func (s *jsonScanner) scanObject(fn func(key, val []byte) bool) bool {
	s.skipWS()
	if s.pos >= len(s.data) || s.data[s.pos] != '{' {
		return false
	}
	s.pos++
	s.skipWS()
	if s.pos < len(s.data) && s.data[s.pos] == '}' {
		s.pos++
		return true
	}
	for {
		s.skipWS()
		keyRaw, ok := s.readStringSlice()
		if !ok {
			return false
		}
		key := unquoteKey(keyRaw)
		s.skipWS()
		if s.pos >= len(s.data) || s.data[s.pos] != ':' {
			return false
		}
		s.pos++
		s.skipWS()
		valStart := s.pos
		if !s.skipValue() {
			return false
		}
		valSlice := s.data[valStart:s.pos]
		if !fn(key, valSlice) {
			return true
		}
		s.skipWS()
		if s.pos >= len(s.data) {
			return false
		}
		switch s.data[s.pos] {
		case ',':
			s.pos++
		case '}':
			s.pos++
			return true
		default:
			return false
		}
	}
}

func (s *jsonScanner) scanArray(fn func(elem []byte) bool) bool {
	s.skipWS()
	if s.pos >= len(s.data) || s.data[s.pos] != '[' {
		return false
	}
	s.pos++
	s.skipWS()
	if s.pos < len(s.data) && s.data[s.pos] == ']' {
		s.pos++
		return true
	}
	for {
		s.skipWS()
		elemStart := s.pos
		if !s.skipValue() {
			return false
		}
		if !fn(s.data[elemStart:s.pos]) {
			return true
		}
		s.skipWS()
		if s.pos >= len(s.data) {
			return false
		}
		switch s.data[s.pos] {
		case ',':
			s.pos++
		case ']':
			s.pos++
			return true
		default:
			return false
		}
	}
}

func (s *jsonScanner) readStringSlice() ([]byte, bool) {
	if s.pos >= len(s.data) || s.data[s.pos] != '"' {
		return nil, false
	}
	start := s.pos
	s.pos++
	for s.pos < len(s.data) {
		b := s.data[s.pos]
		if b == '"' {
			s.pos++
			return s.data[start:s.pos], true
		}
		if b == '\\' {
			s.pos += 2
			continue
		}
		s.pos++
	}
	return nil, false
}

func (s *jsonScanner) skipValue() bool {
	s.skipWS()
	if s.pos >= len(s.data) {
		return false
	}
	switch s.data[s.pos] {
	case '"':
		_, ok := s.readStringSlice()
		return ok
	case '{', '[':
		depth := 0
		for s.pos < len(s.data) {
			switch s.data[s.pos] {
			case '"':
				if _, ok := s.readStringSlice(); !ok {
					return false
				}
				continue
			case '{', '[':
				depth++
			case '}', ']':
				depth--
				if depth == 0 {
					s.pos++
					return true
				}
			}
			s.pos++
		}
		return false
	case 't':
		if s.pos+4 <= len(s.data) && string(s.data[s.pos:s.pos+4]) == "true" {
			s.pos += 4
			return true
		}
		return false
	case 'f':
		if s.pos+5 <= len(s.data) && string(s.data[s.pos:s.pos+5]) == "false" {
			s.pos += 5
			return true
		}
		return false
	case 'n':
		if s.pos+4 <= len(s.data) && string(s.data[s.pos:s.pos+4]) == "null" {
			s.pos += 4
			return true
		}
		return false
	default:
		// JSON number
		start := s.pos
		for s.pos < len(s.data) {
			c := s.data[s.pos]
			if (c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E' {
				s.pos++
			} else {
				break
			}
		}
		return s.pos > start
	}
}

func unquoteKey(raw []byte) []byte {
	if len(raw) < 2 {
		return raw
	}
	inner := raw[1 : len(raw)-1]
	if bytes.IndexByte(inner, '\\') < 0 {
		return inner
	}
	var s string
	if err := json.Unmarshal(raw, &s); err != nil {
		return inner
	}
	return []byte(s)
}

var prefixHasherPool = sync.Pool{
	New: func() any {
		return &prefixHasher{h: sha256.New()}
	},
}

type prefixHasher struct {
	h       hash.Hash
	buf     [4096]byte
	n       int
	scratch [4096]byte
}

func acquirePrefixHasher() *prefixHasher {
	ph := prefixHasherPool.Get().(*prefixHasher)
	ph.h.Reset()
	ph.n = 0
	return ph
}

func releasePrefixHasher(ph *prefixHasher) {
	prefixHasherPool.Put(ph)
}

func (p *prefixHasher) flush() {
	if p.n > 0 {
		_, _ = p.h.Write(p.buf[:p.n])
		p.n = 0
	}
}

func (p *prefixHasher) writeByte(b byte) {
	if p.n == len(p.buf) {
		p.flush()
	}
	p.buf[p.n] = b
	p.n++
}

func (p *prefixHasher) writeBytes(b []byte) {
	if len(b) == 0 {
		return
	}
	if p.n+len(b) <= len(p.buf) {
		copy(p.buf[p.n:], b)
		p.n += len(b)
		return
	}
	p.flush()
	if len(b) >= len(p.buf) {
		_, _ = p.h.Write(b)
		return
	}
	copy(p.buf[:], b)
	p.n = len(b)
}

func (p *prefixHasher) writeString(s string) {
	for len(s) > 0 {
		avail := len(p.buf) - p.n
		if avail == 0 {
			p.flush()
			avail = len(p.buf)
		}
		k := copy(p.buf[p.n:], s)
		p.n += k
		s = s[k:]
	}
}

func (p *prefixHasher) writeTagLen(tag string, n uint64) {
	p.writeString(tag)
	p.writeByte(':')
	if len(p.buf)-p.n < 8 {
		p.flush()
	}
	binary.BigEndian.PutUint64(p.buf[p.n:p.n+8], n)
	p.n += 8
}

func (p *prefixHasher) writeTaggedString(tag, s string) {
	p.writeTagLen(tag, uint64(len(s)))
	p.writeString(s)
	p.writeByte(0)
}

func (p *prefixHasher) writeTaggedBytes(tag string, b []byte) {
	p.writeTagLen(tag, uint64(len(b)))
	p.writeBytes(b)
	p.writeByte(0)
}

func (p *prefixHasher) sum(dst []byte) []byte {
	p.flush()
	return p.h.Sum(dst)
}

const (
	toolsCanonCacheCap      = 64
	toolsCanonCacheMaxBytes = 256 * 1024
)

type toolsCanonEntry struct {
	key     [sha256.Size]byte
	canon   []byte
	usedSeq uint64
	valid   bool
}

type toolsCanonCache struct {
	mu      sync.Mutex
	seq     uint64
	index   map[[sha256.Size]byte]int
	entries [toolsCanonCacheCap]toolsCanonEntry
}

var defaultToolsCanonCache toolsCanonCache

func (c *toolsCanonCache) get(key [sha256.Size]byte) ([]byte, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.index == nil {
		return nil, false
	}
	idx, ok := c.index[key]
	if !ok {
		return nil, false
	}
	c.seq++
	c.entries[idx].usedSeq = c.seq
	return c.entries[idx].canon, true
}

func (c *toolsCanonCache) put(key [sha256.Size]byte, canon []byte) {
	if len(canon) > toolsCanonCacheMaxBytes {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.index == nil {
		c.index = make(map[[sha256.Size]byte]int, toolsCanonCacheCap)
	}
	c.seq++
	if idx, ok := c.index[key]; ok {
		c.entries[idx].canon = canon
		c.entries[idx].usedSeq = c.seq
		return
	}
	slot := -1
	var minSeq uint64
	for i := range c.entries {
		if !c.entries[i].valid {
			slot = i
			break
		}
		if slot < 0 || c.entries[i].usedSeq < minSeq {
			slot = i
			minSeq = c.entries[i].usedSeq
		}
	}
	if c.entries[slot].valid {
		delete(c.index, c.entries[slot].key)
	}
	c.entries[slot] = toolsCanonEntry{
		key:     key,
		canon:   canon,
		usedSeq: c.seq,
		valid:   true,
	}
	c.index[key] = slot
}

func writeTaggedCanonicalToolsJSON(h *prefixHasher, tag string, raw []byte) int {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		h.writeTaggedBytes(tag, nil)
		return 0
	}
	rawKey := sha256.Sum256(trimmed)
	canon, hit := defaultToolsCanonCache.get(rawKey)
	if !hit {
		canon = canonicalizeJSON(trimmed)
		if len(canon) <= toolsCanonCacheMaxBytes {
			cached := canon
			if len(cached) > 0 && &cached[0] == &trimmed[0] {
				cached = append([]byte(nil), cached...)
			}
			defaultToolsCanonCache.put(rawKey, cached)
		}
	}
	h.writeTaggedBytes(tag, canon)
	return len(canon)
}

func writeTaggedCanonicalJSON(h *prefixHasher, tag string, raw []byte) int {
	canon := canonicalizeJSON(raw)
	h.writeTaggedBytes(tag, canon)
	return len(canon)
}

func canonicalizeJSON(raw []byte) []byte {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return nil
	}
	dec := json.NewDecoder(bytes.NewReader(trimmed))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return trimmed
	}
	out, err := json.Marshal(v)
	if err != nil {
		return trimmed
	}
	return out
}
