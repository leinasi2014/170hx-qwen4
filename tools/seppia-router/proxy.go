package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httptrace"
	"strings"
	"sync"
	"syscall"
	"time"
)

var sseBufPool = sync.Pool{
	New: func() any {
		b := make([]byte, 32*1024)
		return &b
	},
}

const (
	staleConnRetryWindow = 250 * time.Millisecond
	maxSSDRestoreRebinds = 16
)

type Proxy struct {
	router           *Router
	cfg              Config
	client           *http.Client
	freshClient      *http.Client
	statsClient      *http.Client
	logger           *log.Logger
	maxBody          int64
	staleRetryWindow time.Duration
}

func NewProxy(router *Router, cfg Config, logger *log.Logger) *Proxy {
	respHeaderTimeout := time.Duration(0)
	if cfg.RequestTimeout > 0 {
		respHeaderTimeout = cfg.RequestTimeout
	}

	dialer := &net.Dialer{
		Timeout:   5 * time.Second,
		KeepAlive: 30 * time.Second,
	}

	transport := &http.Transport{
		Proxy:                 nil,
		DialContext:           dialer.DialContext,
		ForceAttemptHTTP2:     false,
		MaxIdleConns:          32,
		MaxIdleConnsPerHost:   4,
		IdleConnTimeout:       3 * time.Second,
		ResponseHeaderTimeout: respHeaderTimeout,
		ExpectContinueTimeout: 1 * time.Second,
		DisableCompression:    true,
	}

	// Dedicated fresh-connection transport used solely for 1-shot retries when a
	// reused keep-alive socket returns io.EOF / connection reset before headers.
	freshTransport := &http.Transport{
		Proxy:                 nil,
		DialContext:           dialer.DialContext,
		ForceAttemptHTTP2:     false,
		DisableKeepAlives:     true,
		ResponseHeaderTimeout: respHeaderTimeout,
		ExpectContinueTimeout: 1 * time.Second,
		DisableCompression:    true,
	}

	statsTransport := &http.Transport{
		Proxy: nil,
		DialContext: (&net.Dialer{
			Timeout: 1 * time.Second,
		}).DialContext,
		DisableKeepAlives:  true,
		DisableCompression: true,
	}

	maxBodyMB := cfg.MaxBodyMB
	if maxBodyMB <= 0 {
		maxBodyMB = 256
	}

	return &Proxy{
		router: router,
		cfg:    cfg,
		client: &http.Client{
			Transport: transport,
		},
		freshClient: &http.Client{
			Transport: freshTransport,
		},
		statsClient: &http.Client{
			Transport: statsTransport,
			Timeout:   2 * time.Second,
		},
		logger:           logger,
		maxBody:          int64(maxBodyMB) * 1024 * 1024,
		staleRetryWindow: staleConnRetryWindow,
	}
}

func (p *Proxy) CloseIdleConnections() {
	p.client.CloseIdleConnections()
	p.freshClient.CloseIdleConnections()
	p.statsClient.CloseIdleConnections()
}

func normalizePath(raw string) string {
	path := raw
	for len(path) > 1 && strings.HasSuffix(path, "/") {
		path = path[:len(path)-1]
	}
	return path
}

type apiProtocol int

const (
	protoOpenAIChat apiProtocol = iota
	protoAnthropic
	protoOpenAIResponses
)

func isAnthropicPath(path string) bool {
	return path == "/v1/messages" || path == "/messages" ||
		strings.HasPrefix(path, "/v1/messages/") || strings.HasPrefix(path, "/messages/")
}

func extractResponseID(path string) (string, bool) {
	var rest string
	switch {
	case strings.HasPrefix(path, "/v1/responses/"):
		rest = path[len("/v1/responses/"):]
	case strings.HasPrefix(path, "/responses/"):
		rest = path[len("/responses/"):]
	default:
		return "", false
	}
	if rest == "" || strings.Contains(rest, "/") || rest == "input_tokens" {
		return "", false
	}
	return rest, true
}

func upstreamTargetPath(path, rawQuery string) string {
	if rawQuery != "" {
		return path + "?" + rawQuery
	}
	return path
}

func (p *Proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	path := normalizePath(r.URL.Path)

	switch r.Method {
	case http.MethodPost:
		switch path {
		case "/v1/chat/completions":
			p.handleInference(w, r, protoOpenAIChat, path)
			return
		case "/v1/messages", "/messages":
			p.handleInference(w, r, protoAnthropic, path)
			return
		case "/v1/messages/count_tokens", "/messages/count_tokens":
			p.handleStatelessPost(w, r, protoAnthropic, path, false)
			return
		case "/v1/responses", "/responses":
			p.handleInference(w, r, protoOpenAIResponses, path)
			return
		case "/v1/responses/input_tokens", "/responses/input_tokens":
			p.handleStatelessPost(w, r, protoOpenAIResponses, path, true)
			return
		}
		if isAnthropicPath(path) {
			writeAnthropicError(w, http.StatusNotFound, "no route for POST "+path)
			return
		}
		writeOpenAIError(w, http.StatusNotFound, "no route for POST "+path)
	case http.MethodGet:
		switch {
		case path == "/health":
			p.handleHealth(w, r)
		case path == "/v1/stats":
			p.handleStats(w, r)
		case path == "/v1/models" || strings.HasPrefix(path, "/v1/models/"):
			p.proxyToFirstHealthy(w, r)
		case path == "/v1/logs" || path == "/" || path == "/index.html":
			p.proxyToFirstHealthy(w, r)
		default:
			if respID, ok := extractResponseID(path); ok {
				p.handleResponseByID(w, r, respID, path)
				return
			}
			if isAnthropicPath(path) {
				writeAnthropicError(w, http.StatusNotFound, "no route for GET "+path)
				return
			}
			writeOpenAIError(w, http.StatusNotFound, "no route for GET "+path)
		}
	case http.MethodDelete:
		if respID, ok := extractResponseID(path); ok {
			p.handleResponseByID(w, r, respID, path)
			return
		}
		if isAnthropicPath(path) {
			writeAnthropicError(w, http.StatusNotFound, "no route for DELETE "+path)
			return
		}
		writeOpenAIError(w, http.StatusNotFound, "no route for DELETE "+path)
	default:
		if isAnthropicPath(path) {
			writeAnthropicError(w, http.StatusMethodNotAllowed, "method not allowed: "+r.Method)
			return
		}
		writeOpenAIError(w, http.StatusMethodNotAllowed, "method not allowed: "+r.Method)
	}
}

func (p *Proxy) handleHealth(w http.ResponseWriter, _ *http.Request) {
	snap := p.router.HealthSnapshot()
	status := http.StatusOK
	if snap.HealthyWorkers == 0 {
		status = http.StatusServiceUnavailable
	}
	writeJSON(w, status, snap)
}

func (p *Proxy) handleStats(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), 2*time.Second)
	defer cancel()

	healthy := p.router.HealthyWorkers()
	workerStats := make(map[string]json.RawMessage, len(healthy))
	var mu sync.Mutex
	var wg sync.WaitGroup

	for _, worker := range healthy {
		wg.Add(1)
		go func(wk *Worker) {
			defer wg.Done()
			raw := p.fetchWorkerStats(ctx, wk)
			mu.Lock()
			workerStats[wk.Name] = raw
			mu.Unlock()
		}(worker)
	}
	wg.Wait()

	payload := struct {
		Workers map[string]json.RawMessage `json:"workers"`
		Router  RouterTelemetry            `json:"router"`
	}{
		Workers: workerStats,
		Router:  p.router.TelemetrySnapshot(),
	}
	writeJSON(w, http.StatusOK, payload)
}

func (p *Proxy) fetchWorkerStats(ctx context.Context, wk *Worker) json.RawMessage {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, wk.BaseURL+"/v1/stats", nil)
	if err != nil {
		return marshalErrorRaw(err.Error())
	}
	resp, err := p.statsClient.Do(req)
	if err != nil {
		return marshalErrorRaw(err.Error())
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, 4*1024*1024))
	if err != nil {
		return marshalErrorRaw(err.Error())
	}
	if resp.StatusCode != http.StatusOK {
		return marshalErrorRaw(fmt.Sprintf("upstream status %d", resp.StatusCode))
	}
	trimmed := bytes.TrimSpace(body)
	if !json.Valid(trimmed) {
		return marshalErrorRaw("invalid upstream json")
	}
	return json.RawMessage(trimmed)
}

func marshalErrorRaw(msg string) json.RawMessage {
	b, _ := json.Marshal(map[string]string{"error": msg})
	return json.RawMessage(b)
}

func (p *Proxy) proxyToFirstHealthy(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), 30*time.Second)
	defer cancel()

	maxAttempts := p.router.WorkerCount()
	if maxAttempts < 1 {
		maxAttempts = 1
	}
	excluded := make(map[string]bool, maxAttempts)

	var (
		wk      *Worker
		resp    *http.Response
		lastErr error
	)
	for attempt := 0; attempt < maxAttempts; attempt++ {
		wk = p.router.FirstHealthyWorkerExcluding(excluded)
		if wk == nil {
			if lastErr != nil {
				writeOpenAIError(w, http.StatusBadGateway, "upstream request failed: "+lastErr.Error())
				return
			}
			writeOpenAIError(w, http.StatusServiceUnavailable, "no healthy backend workers available")
			return
		}
		targetURL := wk.BaseURL + r.URL.RequestURI()
		upReq, err := http.NewRequestWithContext(ctx, r.Method, targetURL, nil)
		if err != nil {
			writeOpenAIError(w, http.StatusBadGateway, err.Error())
			return
		}
		copyRequestHeaders(upReq.Header, r.Header)

		var doErr error
		resp, doErr = p.client.Do(upReq)
		if doErr == nil {
			break
		}
		if r.Context().Err() != nil {
			p.router.RecordClientCancel()
			return
		}
		lastErr = doErr
		if isDialConnectError(doErr) {
			p.router.MarkUnhealthy(wk, doErr.Error())
			excluded[wk.Name] = true
			continue
		}
		writeOpenAIError(w, http.StatusBadGateway, "upstream request failed: "+doErr.Error())
		return
	}
	if resp == nil {
		if lastErr != nil {
			writeOpenAIError(w, http.StatusBadGateway, "upstream request failed: "+lastErr.Error())
			return
		}
		writeOpenAIError(w, http.StatusServiceUnavailable, "no healthy backend workers available")
		return
	}
	defer resp.Body.Close()

	copyResponseHeaders(w.Header(), resp.Header)
	w.Header().Set("X-Seppia-Worker", wk.Name)
	w.WriteHeader(resp.StatusCode)
	_, _ = io.Copy(w, resp.Body)
}

func (p *Proxy) handleStatelessPost(w http.ResponseWriter, r *http.Request, proto apiProtocol, upstreamPath string, checkPrevRespID bool) {
	rawBody, err := readBoundedBody(r, p.maxBody)
	if err != nil {
		if errors.Is(err, errBodyTooLarge) {
			writeProtocolError(w, proto, http.StatusRequestEntityTooLarge,
				fmt.Sprintf("request body exceeds limit of %d MB", p.cfg.MaxBodyMB))
			return
		}
		if r.Context().Err() != nil {
			p.router.RecordClientCancel()
			return
		}
		writeProtocolError(w, proto, http.StatusBadRequest, "failed to read request body: "+err.Error())
		return
	}

	timeout := 30 * time.Second
	if p.cfg.RequestTimeout > 0 {
		timeout = p.cfg.RequestTimeout
	}
	ctx, cancel := context.WithTimeout(r.Context(), timeout)
	defer cancel()

	targetPath := upstreamTargetPath(upstreamPath, r.URL.RawQuery)

	if checkPrevRespID {
		if prevID := extractPreviousResponseID(rawBody); prevID != "" {
			if _, wk, healthy, found := p.router.LookupResponseOwner(prevID); found {
				if !healthy {
					writeProtocolError(w, proto, http.StatusServiceUnavailable, "response owner worker is unavailable")
					return
				}
				resp, _, _, reqErr, doErr := p.doPostWithStaleRetry(ctx, r.Context(), wk, targetPath, r.Header, rawBody)
				if reqErr != nil {
					writeProtocolError(w, proto, http.StatusInternalServerError, reqErr.Error())
					return
				}
				if doErr != nil {
					if r.Context().Err() != nil {
						p.router.RecordClientCancel()
						return
					}
					if isDialConnectError(doErr) {
						p.router.MarkUnhealthy(wk, doErr.Error())
						writeProtocolError(w, proto, http.StatusServiceUnavailable, "response owner worker is unavailable")
						return
					}
					if errors.Is(doErr, context.DeadlineExceeded) {
						writeProtocolError(w, proto, http.StatusGatewayTimeout, "upstream request timed out")
						return
					}
					writeProtocolError(w, proto, http.StatusBadGateway, "upstream request failed: "+doErr.Error())
					return
				}
				defer resp.Body.Close()
				copyResponseHeaders(w.Header(), resp.Header)
				w.Header().Set("X-Seppia-Worker", wk.Name)
				w.WriteHeader(resp.StatusCode)
				_, _ = io.Copy(w, resp.Body)
				return
			}
		}
	}

	maxAttempts := p.router.WorkerCount()
	if maxAttempts < 1 {
		maxAttempts = 1
	}
	excluded := make(map[string]bool, maxAttempts)

	var (
		wk            *Worker
		resp          *http.Response
		lastErr       error
		saw503        bool
		last503Header http.Header
		last503Body   []byte
		last503Worker string
	)
	for attempt := 0; attempt < maxAttempts; attempt++ {
		wk = p.router.LeastLoadedHealthyWorkerExcluding(excluded)
		if wk == nil {
			break
		}
		var (
			allowFailover bool
			reqErr, doErr error
		)
		resp, _, allowFailover, reqErr, doErr = p.doPostWithStaleRetry(ctx, r.Context(), wk, targetPath, r.Header, rawBody)
		if reqErr != nil {
			writeProtocolError(w, proto, http.StatusInternalServerError, reqErr.Error())
			return
		}
		if doErr != nil {
			if r.Context().Err() != nil {
				p.router.RecordClientCancel()
				return
			}
			lastErr = doErr
			if isDialConnectError(doErr) {
				p.router.MarkUnhealthy(wk, doErr.Error())
				if allowFailover {
					excluded[wk.Name] = true
					continue
				}
				writeProtocolError(w, proto, http.StatusBadGateway, "upstream request failed: "+doErr.Error())
				return
			}
			if errors.Is(doErr, context.DeadlineExceeded) {
				writeProtocolError(w, proto, http.StatusGatewayTimeout, "upstream request timed out")
				return
			}
			writeProtocolError(w, proto, http.StatusBadGateway, "upstream request failed: "+doErr.Error())
			return
		}
		if resp.StatusCode == http.StatusServiceUnavailable {
			saw503 = true
			last503Header = resp.Header.Clone()
			last503Worker = wk.Name
			last503Body, _ = io.ReadAll(io.LimitReader(resp.Body, 64*1024))
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
			resp = nil
			excluded[wk.Name] = true
			continue
		}
		break
	}

	if resp == nil {
		if saw503 {
			copyResponseHeaders(w.Header(), last503Header)
			if last503Worker != "" {
				w.Header().Set("X-Seppia-Worker", last503Worker)
			}
			w.WriteHeader(http.StatusServiceUnavailable)
			if len(last503Body) > 0 {
				_, _ = w.Write(last503Body)
			} else {
				_, _ = w.Write(fallback503Body(proto))
			}
			return
		}
		if lastErr != nil {
			writeProtocolError(w, proto, http.StatusBadGateway, "upstream request failed: "+lastErr.Error())
			return
		}
		writeProtocolError(w, proto, http.StatusServiceUnavailable, "no healthy backend workers available")
		return
	}
	defer resp.Body.Close()

	copyResponseHeaders(w.Header(), resp.Header)
	w.Header().Set("X-Seppia-Worker", wk.Name)
	w.WriteHeader(resp.StatusCode)
	_, _ = io.Copy(w, resp.Body)
}

func (p *Proxy) handleResponseByID(w http.ResponseWriter, r *http.Request, respID, upstreamPath string) {
	_, wk, healthy, found := p.router.LookupResponseOwner(respID)
	if !found {
		writeOpenAIError(w, http.StatusNotFound, "response not found: "+respID)
		return
	}
	if !healthy {
		writeOpenAIError(w, http.StatusServiceUnavailable, "response owner worker is unavailable")
		return
	}

	ctx, cancel := context.WithTimeout(r.Context(), 30*time.Second)
	defer cancel()

	targetURL := wk.BaseURL + upstreamTargetPath(upstreamPath, r.URL.RawQuery)
	upReq, err := http.NewRequestWithContext(ctx, r.Method, targetURL, nil)
	if err != nil {
		writeOpenAIError(w, http.StatusBadGateway, err.Error())
		return
	}
	copyRequestHeaders(upReq.Header, r.Header)

	resp, doErr := p.client.Do(upReq)
	if doErr != nil {
		if r.Context().Err() != nil {
			p.router.RecordClientCancel()
			return
		}
		if isDialConnectError(doErr) {
			p.router.MarkUnhealthy(wk, doErr.Error())
			writeOpenAIError(w, http.StatusServiceUnavailable, "response owner worker is unavailable")
			return
		}
		if errors.Is(doErr, context.DeadlineExceeded) {
			writeOpenAIError(w, http.StatusGatewayTimeout, "upstream request timed out")
			return
		}
		writeOpenAIError(w, http.StatusBadGateway, "upstream request failed: "+doErr.Error())
		return
	}
	defer resp.Body.Close()

	if (r.Method == http.MethodDelete && resp.StatusCode >= 200 && resp.StatusCode < 300) ||
		resp.StatusCode == http.StatusNotFound {
		p.router.DeleteResponseOwner(respID)
	}

	copyResponseHeaders(w.Header(), resp.Header)
	w.Header().Set("X-Seppia-Worker", wk.Name)
	w.WriteHeader(resp.StatusCode)
	_, _ = io.Copy(w, resp.Body)
}

func (p *Proxy) handleInference(w http.ResponseWriter, r *http.Request, proto apiProtocol, upstreamPath string) {
	rawBody, err := readBoundedBody(r, p.maxBody)
	if err != nil {
		if errors.Is(err, errBodyTooLarge) {
			writeProtocolError(w, proto, http.StatusRequestEntityTooLarge,
				fmt.Sprintf("request body exceeds limit of %d MB", p.cfg.MaxBodyMB))
			return
		}
		if r.Context().Err() != nil {
			p.router.RecordClientCancel()
			return
		}
		writeProtocolError(w, proto, http.StatusBadRequest, "failed to read request body: "+err.Error())
		return
	}

	sid := r.Header.Get("X-Session-ID")
	var fp Fingerprint
	switch proto {
	case protoAnthropic:
		fp = FingerprintAnthropicRequest(rawBody, sid)
	case protoOpenAIResponses:
		fp = FingerprintResponsesRequest(rawBody, sid)
	default:
		fp = FingerprintRequest(rawBody, sid)
	}

	reqCtx := r.Context()
	if p.cfg.RequestTimeout > 0 {
		var cancel context.CancelFunc
		reqCtx, cancel = context.WithTimeout(r.Context(), p.cfg.RequestTimeout)
		defer cancel()
	}

	targetPath := upstreamTargetPath(upstreamPath, r.URL.RawQuery)

	maxAttempts := p.router.WorkerCount()
	if maxAttempts < 1 {
		maxAttempts = 1
	}
	excluded := make(map[string]bool, maxAttempts)

	// Panic-safe resource guards for the active attempt & stream.
	var (
		activeWorker     *Worker
		activeInflight   []string
		activeSemRelease func()
	)
	releaseSem := func() {
		if activeSemRelease != nil {
			fn := activeSemRelease
			activeSemRelease = nil
			fn()
		}
	}
	releaseWorker := func() {
		if activeWorker != nil {
			wk := activeWorker
			hashes := activeInflight
			activeWorker = nil
			activeInflight = nil
			p.router.Release(wk, hashes...)
		}
	}
	releaseReservation := func() {
		if activeWorker != nil {
			wk := activeWorker
			hashes := activeInflight
			activeWorker = nil
			activeInflight = nil
			p.router.ReleaseReservation(wk, hashes...)
		}
	}
	defer func() {
		releaseSem()
		releaseWorker()
	}()

	var (
		sel           Selection
		lastSelErr    error
		resp          *http.Response
		saw503        bool
		last503Header http.Header
		last503Body   []byte
		last503Worker string
	)

	for attempt := 0; attempt < maxAttempts; attempt++ {
		var selErr error
		sel, selErr = p.router.Select(fp, excluded)
		if selErr != nil {
			lastSelErr = selErr
			break
		}
		activeWorker = sel.Worker
		activeInflight = sel.InflightHashes

		// Gate only large (>=64K) SSD-parked restores on the selected worker's host semaphore;
		// never hold inFlight or inflightPrefixes while blocked on the semaphore.
		for rebinds := 0; needsSSDRestoreSlot(sel); rebinds++ {
			if rel, ok := p.router.TryAcquireSSDRestore(sel.Worker); ok {
				activeSemRelease = rel
				p.router.RecordSSDRestore()
				break
			}
			if rebinds >= maxSSDRestoreRebinds {
				break
			}
			waitWorker := sel.Worker
			releaseReservation()
			rel, semErr := p.router.AcquireSSDRestore(reqCtx, waitWorker)
			if semErr != nil {
				if r.Context().Err() != nil {
					p.router.RecordClientCancel()
					return
				}
				writeProtocolError(w, proto, http.StatusGatewayTimeout, "timed out waiting for SSD restore slot")
				return
			}
			activeSemRelease = rel

			sel, selErr = p.router.Select(fp, excluded)
			if selErr != nil {
				lastSelErr = selErr
				releaseSem()
				break
			}
			activeWorker = sel.Worker
			activeInflight = sel.InflightHashes
			if !needsSSDRestoreSlot(sel) {
				releaseSem()
				break
			}
			if sel.Worker.HostKey == waitWorker.HostKey {
				p.router.RecordSSDRestore()
				break
			}
			// Selected worker moved to a different host while waiting; release old host slot and re-check.
			releaseSem()
		}
		if selErr != nil {
			break
		}

		var (
			upReq         *http.Request
			allowFailover bool
			reqErr        error
			doErr         error
		)
		resp, upReq, allowFailover, reqErr, doErr = p.doPostWithStaleRetry(reqCtx, r.Context(), sel.Worker, targetPath, r.Header, rawBody)
		if reqErr != nil {
			releaseSem()
			releaseReservation()
			writeProtocolError(w, proto, http.StatusInternalServerError, reqErr.Error())
			return
		}

		if doErr != nil {
			releaseSem()
			wk := activeWorker
			releaseReservation()

			if r.Context().Err() != nil {
				p.router.RecordClientCancel()
				return
			}
			if isDialConnectError(doErr) {
				p.router.MarkUnhealthy(wk, doErr.Error())
				if allowFailover {
					excluded[wk.Name] = true
					continue
				}
				writeProtocolError(w, proto, http.StatusBadGateway, "upstream request failed: "+doErr.Error())
				return
			}
			if errors.Is(doErr, context.DeadlineExceeded) {
				writeProtocolError(w, proto, http.StatusGatewayTimeout, "upstream request timed out")
				return
			}
			writeProtocolError(w, proto, http.StatusBadGateway, "upstream request failed: "+doErr.Error())
			return
		}

		// Retry on backend 503 (seppia queue full) across remaining healthy workers,
		// marking the rejecting worker saturated so concurrent traffic routes around it.
		if resp.StatusCode == http.StatusServiceUnavailable {
			saw503 = true
			last503Header = resp.Header.Clone()
			last503Worker = activeWorker.Name
			last503Body, _ = io.ReadAll(io.LimitReader(resp.Body, 64*1024))
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
			resp = nil

			releaseSem()
			wk := activeWorker
			releaseReservation()
			p.router.MarkQueueFull(wk)
			excluded[wk.Name] = true
			continue
		}

		if attempt > 0 && sel.Route != RouteRespPin {
			sel.Route = RouteFailover
		}

		// Release large request body immediately for GC now that retries are finished.
		rawBody = nil
		upReq.Body = nil
		upReq.GetBody = nil
		resp.Request = nil
		break
	}

	if resp == nil {
		if saw503 {
			copyResponseHeaders(w.Header(), last503Header)
			if last503Worker != "" {
				w.Header().Set("X-Seppia-Worker", last503Worker)
			}
			w.WriteHeader(http.StatusServiceUnavailable)
			if len(last503Body) > 0 {
				_, _ = w.Write(last503Body)
			} else {
				_, _ = w.Write(fallback503Body(proto))
			}
			return
		}
		if errors.Is(lastSelErr, ErrResponseOwnerUnavailable) {
			writeProtocolError(w, proto, http.StatusServiceUnavailable, "response owner worker is unavailable")
			return
		}
		writeProtocolError(w, proto, http.StatusServiceUnavailable, "no healthy backend workers available")
		return
	}
	defer resp.Body.Close()

	p.router.RecordRoute(sel.Route)

	commitSession := func() {
		if sel.Route == RouteRespPin {
			p.router.CommitPinnedResponse(sel.Worker, fp.PreviousResponseID, fp)
		} else {
			p.router.CommitSession(sel.Worker, fp)
		}
	}
	registerRespOwner := func(respID string, actualPromptTokens int) {
		if proto != protoOpenAIResponses || fp.StoreDisabled || respID == "" {
			return
		}
		p.router.RegisterResponseOwner(respID, sel.Worker.Name, fp.PreviousResponseID, fp.RootHash(), fp.TotalEstTokens, actualPromptTokens)
	}

	acceptedOK := resp.StatusCode >= 200 && resp.StatusCode < 300
	isSSE := strings.Contains(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream")
	if !isSSE {
		p.finishNonStreamResponse(w, r, proto, resp, sel, fp, acceptedOK, commitSession, registerRespOwner, releaseSem, releaseWorker)
		return
	}

	// Do not promote vramSlots on raw SSE 200 headers because seppia returns 200 upon
	// queue admission before running. Wait for first real decode frame without SSE error.
	copyResponseHeaders(w.Header(), resp.Header)
	w.Header().Set("X-Seppia-Worker", sel.Worker.Name)
	w.Header().Set("X-Seppia-Route", string(sel.Route))
	w.WriteHeader(resp.StatusCode)

	flusher, canFlush := w.(http.Flusher)
	if canFlush {
		flusher.Flush()
	}

	insp := newSSEInspector(proto)
	committed := false
	respRegistered := false
	respFinalized := false
	registeredRespID := ""
	usageRecorded := false
	clientAborted := false

	syncInspectorState := func() {
		// Hold ssdRestoreSem until first real decode token (or error / terminal event),
		// ignoring empty role frames, keep-alive comments, message_start, ping, response.created.
		if insp.SawRealDecode() || insp.SawSSEError() || insp.SawDone() {
			releaseSem()
		}
		if acceptedOK && insp.SawRealDecode() && !insp.SawSSEError() && !committed {
			commitSession()
			committed = true
		}
		if proto == protoOpenAIResponses && acceptedOK && !fp.StoreDisabled {
			if insp.SawSSEError() {
				if respRegistered && registeredRespID != "" {
					p.router.DeleteResponseOwner(registeredRespID)
					respRegistered = false
				}
			} else if id := insp.ResponseID(); id != "" && (insp.SawRealDecode() || insp.SawRespCompleted()) {
				if !respRegistered || (insp.SawRespCompleted() && !respFinalized) {
					registerRespOwner(id, insp.PromptTokens())
					registeredRespID = id
					respRegistered = true
					if insp.SawRespCompleted() {
						respFinalized = true
					}
				}
			}
		}
		if !usageRecorded {
			if u, ok := insp.TakeUsage(); ok {
				p.router.RecordUsage(u.promptTokens, u.cachedTokens, u.completionTokens)
				usageRecorded = true
			}
		}
		// Release worker immediately upon terminal SSE event ([DONE], message_stop,
		// response.completed/incomplete/failed), before TCP EOF and before flushing the
		// terminal chunk so immediate client follow-ups never observe stale in_flight/respOwners.
		if insp.SawDone() {
			releaseWorker()
		}
	}

	bufPtr := sseBufPool.Get().(*[]byte)
	defer sseBufPool.Put(bufPtr)
	buf := *bufPtr
	for {
		n, readErr := resp.Body.Read(buf)
		if n > 0 {
			chunk := buf[:n]
			insp.Feed(chunk)
			syncInspectorState()

			if _, writeErr := w.Write(chunk); writeErr != nil {
				clientAborted = true
				break
			}
			if canFlush {
				flusher.Flush()
			}
		}
		if readErr != nil {
			if !errors.Is(readErr, io.EOF) && r.Context().Err() != nil {
				clientAborted = true
			}
			break
		}
	}

	insp.Finalize()
	releaseSem()
	syncInspectorState()

	if proto == protoOpenAIResponses && respRegistered && !respFinalized && (clientAborted || r.Context().Err() != nil) {
		p.router.DeleteResponseOwner(registeredRespID)
	}
	if clientAborted || r.Context().Err() != nil {
		p.router.RecordClientCancel()
	}
}

func (p *Proxy) finishNonStreamResponse(
	w http.ResponseWriter,
	r *http.Request,
	proto apiProtocol,
	resp *http.Response,
	sel Selection,
	fp Fingerprint,
	acceptedOK bool,
	commitSession func(),
	registerRespOwner func(respID string, actualPromptTokens int),
	releaseSem func(),
	releaseWorker func(),
) {
	releaseSem()

	head, err := io.ReadAll(io.LimitReader(resp.Body, maxNonStreamSniffBytes+1))
	if err != nil {
		if r.Context().Err() != nil {
			p.router.RecordClientCancel()
			return
		}
		writeProtocolError(w, proto, http.StatusBadGateway, "upstream read failed: "+err.Error())
		return
	}

	if len(head) <= maxNonStreamSniffBytes {
		switch proto {
		case protoAnthropic:
			if bytes.Contains(head, []byte(`"usage"`)) {
				if u, ok := extractAnthropicUsageJSON(head); ok {
					p.router.RecordUsage(u.promptTokens, u.cachedTokens, u.completionTokens)
				}
			}
			if acceptedOK {
				commitSession()
			}
		case protoOpenAIResponses:
			meta := extractResponsesMetaJSON(head)
			if meta.hasUsage {
				p.router.RecordUsage(meta.usage.promptTokens, meta.usage.cachedTokens, meta.usage.completionTokens)
			}
			if acceptedOK && !meta.failed {
				commitSession()
				if meta.id != "" {
					registerRespOwner(meta.id, meta.usage.promptTokens)
				}
			}
		default:
			if bytes.Contains(head, []byte(`"usage"`)) {
				if u, ok := extractUsageJSON(head); ok {
					p.router.RecordUsage(u.promptTokens, u.cachedTokens, u.completionTokens)
				}
			}
			if acceptedOK {
				commitSession()
			}
		}
		// Release worker slot before writing the complete body so a client's immediate
		// follow-up request never observes stale in_flight or uncommitted state.
		releaseWorker()

		copyResponseHeaders(w.Header(), resp.Header)
		w.Header().Set("X-Seppia-Worker", sel.Worker.Name)
		w.Header().Set("X-Seppia-Route", string(sel.Route))
		w.WriteHeader(resp.StatusCode)
		if len(head) > 0 {
			if _, werr := w.Write(head); werr != nil && r.Context().Err() != nil {
				p.router.RecordClientCancel()
			}
		}
		return
	}

	// Oversized non-SSE response (>2 MiB): stream remaining bytes without Content-Length.
	var oversizedRespID string
	if proto == protoOpenAIResponses && acceptedOK {
		oversizedRespID = extractTopLevelJSONID(head)
	}
	copyResponseHeaders(w.Header(), resp.Header)
	w.Header().Del("Content-Length")
	w.Header().Set("X-Seppia-Worker", sel.Worker.Name)
	w.Header().Set("X-Seppia-Route", string(sel.Route))
	w.WriteHeader(resp.StatusCode)
	if _, werr := w.Write(head); werr != nil {
		if r.Context().Err() != nil {
			p.router.RecordClientCancel()
		}
		return
	}
	if _, cerr := io.Copy(w, resp.Body); cerr != nil && r.Context().Err() != nil {
		p.router.RecordClientCancel()
	}
	if acceptedOK {
		commitSession()
		if oversizedRespID != "" {
			registerRespOwner(oversizedRespID, 0)
		}
	}
}

// needsSSDRestoreSlot gates only idle SSD-parked restores (>=64K est tokens),
// avoiding Head-Of-Line blocking on busy RouteSSDParkedWait workers.
func needsSSDRestoreSlot(sel Selection) bool {
	return sel.Route == RouteSSDParked && sel.MatchedTokens >= ssdRestoreMinTokens
}

func (p *Proxy) buildUpstreamRequest(ctx context.Context, wk *Worker, targetPath string, srcHdr http.Header, rawBody []byte) (*http.Request, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, wk.BaseURL+targetPath, bytes.NewReader(rawBody))
	if err != nil {
		return nil, err
	}
	copyRequestHeaders(req.Header, srcHdr)
	if req.Header.Get("Content-Type") == "" {
		req.Header.Set("Content-Type", "application/json")
	}
	req.ContentLength = int64(len(rawBody))
	return req, nil
}

// doPostWithStaleRetry sends a POST request via p.client and performs a 1-shot retry
// over p.freshClient (fresh TCP dial) only when a reused idle keep-alive socket fails
// with a stale-connection error before execution (write failed or within staleRetryWindow).
// allowFailover is true only when it is safe to retry another worker (connection never executed).
func (p *Proxy) doPostWithStaleRetry(
	reqCtx context.Context,
	clientCtx context.Context,
	wk *Worker,
	targetPath string,
	srcHdr http.Header,
	rawBody []byte,
) (*http.Response, *http.Request, bool, error, error) {
	var (
		traceMu    sync.Mutex
		reusedConn bool
		wasIdle    bool
		wroteReq   bool
		wroteErr   error
		wroteAt    time.Time
	)
	traceCtx := httptrace.WithClientTrace(reqCtx, &httptrace.ClientTrace{
		GotConn: func(info httptrace.GotConnInfo) {
			traceMu.Lock()
			reusedConn = info.Reused
			wasIdle = info.WasIdle
			traceMu.Unlock()
		},
		WroteRequest: func(info httptrace.WroteRequestInfo) {
			traceMu.Lock()
			wroteReq = true
			wroteErr = info.Err
			wroteAt = time.Now()
			traceMu.Unlock()
		},
	})
	upReq, reqErr := p.buildUpstreamRequest(traceCtx, wk, targetPath, srcHdr, rawBody)
	if reqErr != nil {
		return nil, nil, false, reqErr, nil
	}
	resp, doErr := p.client.Do(upReq)
	if doErr == nil {
		return resp, upReq, false, nil, nil
	}

	traceMu.Lock()
	gotReused := reusedConn
	gotIdle := wasIdle
	gotWrote := wroteReq
	gotWroteErr := wroteErr
	gotWroteAt := wroteAt
	traceMu.Unlock()

	window := p.staleRetryWindow
	if window <= 0 {
		window = staleConnRetryWindow
	}
	if reqCtx.Err() == nil && clientCtx.Err() == nil && gotReused && gotIdle && rawBody != nil &&
		!isDialConnectError(doErr) && isStaleConnError(doErr) &&
		(!gotWrote || gotWroteErr != nil || time.Since(gotWroteAt) < window) {
		retryReq, retryReqErr := p.buildUpstreamRequest(reqCtx, wk, targetPath, srcHdr, rawBody)
		if retryReqErr != nil {
			return nil, nil, false, retryReqErr, nil
		}
		resp, doErr = p.freshClient.Do(retryReq)
		allowFailover := doErr != nil && isDialConnectError(doErr) && (!gotWrote || gotWroteErr != nil)
		return resp, retryReq, allowFailover, nil, doErr
	}
	return resp, upReq, isDialConnectError(doErr), nil, doErr
}

func isStaleConnError(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) ||
		errors.Is(err, syscall.ECONNRESET) || errors.Is(err, syscall.EPIPE) {
		return true
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "connection reset by peer") ||
		strings.Contains(msg, "broken pipe") ||
		strings.Contains(msg, "wsarecv: an existing connection was forcibly closed")
}

var errBodyTooLarge = errors.New("request body too large")

func readBoundedBody(r *http.Request, maxBytes int64) ([]byte, error) {
	defer r.Body.Close()
	if r.ContentLength > maxBytes {
		return nil, errBodyTooLarge
	}

	if r.ContentLength > 0 {
		maxInt := int64(^uint(0) >> 1)
		prealloc := r.ContentLength
		if prealloc <= maxInt-bytes.MinRead-1 {
			prealloc += bytes.MinRead + 1
		}
		buf := bytes.NewBuffer(make([]byte, 0, prealloc))
		limited := io.LimitReader(r.Body, maxBytes+1)
		n, err := buf.ReadFrom(limited)
		if err != nil {
			return nil, err
		}
		if n > maxBytes {
			return nil, errBodyTooLarge
		}
		return buf.Bytes(), nil
	}

	limited := io.LimitReader(r.Body, maxBytes+1)
	data, err := io.ReadAll(limited)
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > maxBytes {
		return nil, errBodyTooLarge
	}
	return data, nil
}

func isDialConnectError(err error) bool {
	if err == nil {
		return false
	}
	var opErr *net.OpError
	if errors.As(err, &opErr) {
		if opErr.Op == "dial" {
			return true
		}
	}
	if errors.Is(err, syscall.ECONNREFUSED) {
		return true
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "connection refused") ||
		strings.Contains(msg, "no such host") ||
		strings.Contains(msg, "network is unreachable") ||
		strings.Contains(msg, "connectex:")
}

var hopByHopHeaders = map[string]bool{
	"Connection":          true,
	"Keep-Alive":          true,
	"Proxy-Authenticate":  true,
	"Proxy-Authorization": true,
	"Te":                  true,
	"Trailers":            true,
	"Transfer-Encoding":   true,
	"Upgrade":             true,
}

func dynamicConnectionHeaders(src http.Header) map[string]bool {
	vals := src.Values("Connection")
	if len(vals) == 0 {
		return nil
	}
	skip := make(map[string]bool)
	for _, v := range vals {
		for _, tok := range strings.Split(v, ",") {
			if name := strings.TrimSpace(tok); name != "" {
				skip[http.CanonicalHeaderKey(name)] = true
			}
		}
	}
	return skip
}

func copyRequestHeaders(dst, src http.Header) {
	dynSkip := dynamicConnectionHeaders(src)
	for k, vals := range src {
		ck := http.CanonicalHeaderKey(k)
		if hopByHopHeaders[ck] || dynSkip[ck] || ck == "Host" || ck == "Content-Length" || ck == "Accept-Encoding" || ck == "Expect" {
			continue
		}
		for _, v := range vals {
			dst.Add(k, v)
		}
	}
}

func copyResponseHeaders(dst, src http.Header) {
	dynSkip := dynamicConnectionHeaders(src)
	for k, vals := range src {
		ck := http.CanonicalHeaderKey(k)
		if hopByHopHeaders[ck] || dynSkip[ck] {
			continue
		}
		for _, v := range vals {
			dst.Add(k, v)
		}
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	b, err := json.Marshal(v)
	if err != nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"error":{"message":"json encode error","type":"server_error","param":null,"code":500}}`))
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(b)
}

func writeOpenAIError(w http.ResponseWriter, status int, message string) {
	kind := "server_error"
	switch status {
	case http.StatusBadRequest, http.StatusRequestEntityTooLarge:
		kind = "invalid_request_error"
	case http.StatusNotFound:
		kind = "not_found_error"
	case http.StatusServiceUnavailable:
		kind = "server_busy"
	case http.StatusGatewayTimeout:
		kind = "timeout_error"
	}
	body := map[string]any{
		"error": map[string]any{
			"message": message,
			"type":    kind,
			"param":   nil,
			"code":    status,
		},
	}
	writeJSON(w, status, body)
}

func writeAnthropicError(w http.ResponseWriter, status int, message string) {
	kind := "api_error"
	switch status {
	case http.StatusBadRequest, http.StatusRequestEntityTooLarge, http.StatusMethodNotAllowed:
		kind = "invalid_request_error"
	case http.StatusNotFound:
		kind = "not_found_error"
	case http.StatusServiceUnavailable:
		kind = "overloaded_error"
	}
	body := map[string]any{
		"type": "error",
		"error": map[string]any{
			"type":    kind,
			"message": message,
		},
	}
	writeJSON(w, status, body)
}

func writeProtocolError(w http.ResponseWriter, proto apiProtocol, status int, message string) {
	if proto == protoAnthropic {
		writeAnthropicError(w, status, message)
		return
	}
	writeOpenAIError(w, status, message)
}

func fallback503Body(proto apiProtocol) []byte {
	if proto == protoAnthropic {
		return []byte(`{"type":"error","error":{"type":"overloaded_error","message":"all healthy backends returned 503 queue full"}}`)
	}
	return []byte(`{"error":{"message":"all healthy backends returned 503 queue full","type":"server_busy","param":null,"code":503}}`)
}

type parsedUsage struct {
	promptTokens     int
	cachedTokens     int
	completionTokens int
}

type usageEnvelope struct {
	Usage *usageFields `json:"usage"`
}

type usageFields struct {
	PromptTokens         int  `json:"prompt_tokens"`
	CompletionTokens     int  `json:"completion_tokens"`
	PromptCacheHitTokens *int `json:"prompt_cache_hit_tokens"`
	PromptTokensDetails  *struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
}

type sseProbeFrame struct {
	Error   json.RawMessage `json:"error"`
	Choices []struct {
		Delta struct {
			Content          string          `json:"content"`
			ReasoningContent string          `json:"reasoning_content"`
			ToolCalls        json.RawMessage `json:"tool_calls"`
		} `json:"delta"`
		FinishReason json.RawMessage `json:"finish_reason"`
	} `json:"choices"`
	Usage *usageFields `json:"usage"`
}

type anthropicUsageFields struct {
	InputTokens              *int `json:"input_tokens"`
	OutputTokens             *int `json:"output_tokens"`
	CacheReadInputTokens     *int `json:"cache_read_input_tokens"`
	CacheCreationInputTokens *int `json:"cache_creation_input_tokens"`
}

type anthropicNonStreamEnvelope struct {
	Usage *anthropicUsageFields `json:"usage"`
}

type anthropicSSEFrame struct {
	Type         string          `json:"type"`
	Error        json.RawMessage `json:"error"`
	ContentBlock *struct {
		Type     string `json:"type"`
		Text     string `json:"text"`
		Thinking string `json:"thinking"`
	} `json:"content_block"`
	Delta *struct {
		Type        string          `json:"type"`
		Text        string          `json:"text"`
		Thinking    string          `json:"thinking"`
		PartialJSON string          `json:"partial_json"`
		StopReason  json.RawMessage `json:"stop_reason"`
	} `json:"delta"`
	Message *struct {
		Usage *anthropicUsageFields `json:"usage"`
	} `json:"message"`
	Usage *anthropicUsageFields `json:"usage"`
}

type responsesUsageFields struct {
	InputTokens        int `json:"input_tokens"`
	OutputTokens       int `json:"output_tokens"`
	InputTokensDetails *struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"input_tokens_details"`
}

type responsesNonStreamEnvelope struct {
	ID     string                `json:"id"`
	Status string                `json:"status"`
	Error  json.RawMessage       `json:"error"`
	Usage  *responsesUsageFields `json:"usage"`
}

type responsesSSEFrame struct {
	Type     string          `json:"type"`
	Delta    json.RawMessage `json:"delta"`
	Error    json.RawMessage `json:"error"`
	Response *struct {
		ID     string                `json:"id"`
		Status string                `json:"status"`
		Error  json.RawMessage       `json:"error"`
		Usage  *responsesUsageFields `json:"usage"`
	} `json:"response"`
}

type responsesMeta struct {
	id       string
	failed   bool
	hasUsage bool
	usage    parsedUsage
}

const maxNonStreamSniffBytes = 2 * 1024 * 1024

// sseInspector passively inspects SSE frames across arbitrary TCP chunk boundaries
// for OpenAI Chat Completions, Anthropic Messages, and OpenAI Responses streams.
type sseInspector struct {
	proto            apiProtocol
	lineBuf          bytes.Buffer
	skipUntilNewline bool
	currentEvent     string
	sawRealDecode    bool
	sawSSEError      bool
	sawDone          bool
	sawRespCompleted bool
	respID           string
	promptTokens     int
	hasUsage         bool
	usage            parsedUsage

	// Anthropic splits usage across message_start and message_delta.
	sawAnthroUsage  bool
	anthroPublished bool
	anthroInput     int
	anthroCacheRead int
	anthroCacheMake int
	anthroOutput    int
}

func newSSEInspector(proto apiProtocol) *sseInspector {
	return &sseInspector{proto: proto}
}

func (s *sseInspector) SawRealDecode() bool    { return s.sawRealDecode }
func (s *sseInspector) SawSSEError() bool      { return s.sawSSEError }
func (s *sseInspector) SawDone() bool          { return s.sawDone }
func (s *sseInspector) SawRespCompleted() bool { return s.sawRespCompleted }
func (s *sseInspector) ResponseID() string     { return s.respID }
func (s *sseInspector) PromptTokens() int      { return s.promptTokens }

func (s *sseInspector) Feed(chunk []byte) {
	for len(chunk) > 0 {
		idx := bytes.IndexByte(chunk, '\n')
		if s.skipUntilNewline {
			if idx < 0 {
				return
			}
			s.skipUntilNewline = false
			chunk = chunk[idx+1:]
			continue
		}
		if idx < 0 {
			if s.lineBuf.Len()+len(chunk) > maxNonStreamSniffBytes {
				s.lineBuf.Reset()
				s.currentEvent = ""
				s.skipUntilNewline = true
				return
			}
			_, _ = s.lineBuf.Write(chunk)
			return
		}
		if s.lineBuf.Len()+idx > maxNonStreamSniffBytes {
			s.lineBuf.Reset()
			s.currentEvent = ""
			chunk = chunk[idx+1:]
			continue
		}
		if s.lineBuf.Len() > 0 {
			_, _ = s.lineBuf.Write(chunk[:idx])
			s.parseSSELine(s.lineBuf.Bytes())
			s.lineBuf.Reset()
		} else {
			s.parseSSELine(chunk[:idx])
		}
		chunk = chunk[idx+1:]
	}
}

func (s *sseInspector) Finalize() {
	if s.skipUntilNewline {
		s.lineBuf.Reset()
		s.skipUntilNewline = false
	} else if s.lineBuf.Len() > 0 {
		s.parseSSELine(s.lineBuf.Bytes())
		s.lineBuf.Reset()
	}
	if s.proto == protoAnthropic && s.sawAnthroUsage && !s.anthroPublished && (s.sawRealDecode || s.sawDone) {
		s.publishAnthropicUsage()
	}
}

func (s *sseInspector) TakeUsage() (parsedUsage, bool) {
	if !s.hasUsage {
		return parsedUsage{}, false
	}
	u := s.usage
	s.hasUsage = false
	return u, true
}

func (s *sseInspector) parseSSELine(line []byte) {
	line = bytes.TrimSpace(line)
	if len(line) == 0 {
		s.currentEvent = ""
		return
	}
	if line[0] == ':' {
		// Ignore ": keep-alive" comments.
		return
	}
	if bytes.HasPrefix(line, []byte("event:")) {
		s.currentEvent = string(bytes.TrimSpace(line[len("event:"):]))
		return
	}
	if !bytes.HasPrefix(line, []byte("data:")) {
		return
	}
	payload := bytes.TrimSpace(line[len("data:"):])
	if len(payload) == 0 {
		return
	}

	switch s.proto {
	case protoAnthropic:
		s.parseAnthropicPayload(payload)
	case protoOpenAIResponses:
		s.parseResponsesPayload(payload)
	default:
		s.parseOpenAIChatPayload(payload)
	}
	s.currentEvent = ""
}

func (s *sseInspector) parseOpenAIChatPayload(payload []byte) {
	if bytes.Equal(payload, []byte("[DONE]")) {
		s.sawDone = true
		return
	}

	// Fast path once real decode has already started: only decode lines that may contain usage or error.
	if s.sawRealDecode {
		maybeUsage := bytes.Contains(payload, []byte(`"usage"`)) &&
			!bytes.Contains(payload, []byte(`"usage":null`)) &&
			!bytes.Contains(payload, []byte(`"usage": null`))
		maybeError := bytes.Contains(payload, []byte(`"error"`))
		if !maybeUsage && !maybeError {
			return
		}
	}

	var frame sseProbeFrame
	if err := json.Unmarshal(payload, &frame); err != nil {
		return
	}
	if isNonNullJSON(frame.Error) {
		s.sawSSEError = true
	}
	if !s.sawRealDecode {
		for i := range frame.Choices {
			c := &frame.Choices[i]
			if c.Delta.Content != "" ||
				c.Delta.ReasoningContent != "" ||
				!isEmptyJSONListOrNull(c.Delta.ToolCalls) ||
				isNonNullJSON(c.FinishReason) {
				s.sawRealDecode = true
				break
			}
		}
	}
	if frame.Usage != nil {
		if u, ok := normalizeUsageFields(frame.Usage); ok {
			s.usage = u
			s.hasUsage = true
			s.promptTokens = u.promptTokens
		}
	}
}

func (s *sseInspector) mergeAnthropicUsage(u *anthropicUsageFields) {
	if u == nil {
		return
	}
	s.sawAnthroUsage = true
	if u.InputTokens != nil {
		s.anthroInput = *u.InputTokens
	}
	if u.CacheReadInputTokens != nil {
		s.anthroCacheRead = *u.CacheReadInputTokens
	}
	if u.CacheCreationInputTokens != nil {
		s.anthroCacheMake = *u.CacheCreationInputTokens
	}
	if u.OutputTokens != nil {
		s.anthroOutput = *u.OutputTokens
	}
}

func (s *sseInspector) publishAnthropicUsage() {
	if !s.sawAnthroUsage {
		return
	}
	prompt := s.anthroInput + s.anthroCacheRead + s.anthroCacheMake
	if prompt == 0 && s.anthroCacheRead == 0 && s.anthroOutput == 0 {
		return
	}
	s.usage = parsedUsage{
		promptTokens:     prompt,
		cachedTokens:     s.anthroCacheRead,
		completionTokens: s.anthroOutput,
	}
	s.promptTokens = prompt
	s.hasUsage = true
	s.anthroPublished = true
}

func (s *sseInspector) parseAnthropicPayload(payload []byte) {
	if s.sawRealDecode {
		switch s.currentEvent {
		case "content_block_delta", "content_block_start", "content_block_stop", "ping":
			return
		case "":
			if !bytes.Contains(payload, []byte(`"message_delta"`)) &&
				!bytes.Contains(payload, []byte(`"message_stop"`)) &&
				!bytes.Contains(payload, []byte(`"message_start"`)) &&
				!bytes.Contains(payload, []byte(`"error"`)) &&
				!bytes.Contains(payload, []byte(`"usage"`)) {
				return
			}
		}
	}

	var frame anthropicSSEFrame
	if err := json.Unmarshal(payload, &frame); err != nil {
		return
	}
	evType := frame.Type
	if evType == "" {
		evType = s.currentEvent
	}
	if isNonNullJSON(frame.Error) {
		s.sawSSEError = true
	}

	switch evType {
	case "ping":
		return
	case "message_start":
		if frame.Message != nil && frame.Message.Usage != nil {
			s.mergeAnthropicUsage(frame.Message.Usage)
		}
	case "content_block_start":
		if frame.ContentBlock != nil {
			if frame.ContentBlock.Type == "tool_use" ||
				(frame.ContentBlock.Type == "text" && frame.ContentBlock.Text != "") ||
				(frame.ContentBlock.Type == "thinking" && frame.ContentBlock.Thinking != "") {
				s.sawRealDecode = true
			}
		}
	case "content_block_delta":
		if frame.Delta != nil {
			switch frame.Delta.Type {
			case "text_delta":
				if frame.Delta.Text != "" {
					s.sawRealDecode = true
				}
			case "thinking_delta":
				if frame.Delta.Thinking != "" {
					s.sawRealDecode = true
				}
			case "input_json_delta":
				if frame.Delta.PartialJSON != "" {
					s.sawRealDecode = true
				}
			}
		}
	case "message_delta":
		if frame.Delta != nil && isNonNullJSON(frame.Delta.StopReason) {
			s.sawRealDecode = true
		}
		if frame.Usage != nil {
			s.mergeAnthropicUsage(frame.Usage)
		}
		s.publishAnthropicUsage()
	case "message_stop":
		s.sawDone = true
		if !s.anthroPublished {
			s.publishAnthropicUsage()
		}
	case "error":
		s.sawSSEError = true
	}
}

func isNonEmptyResponsesDelta(raw json.RawMessage) bool {
	t := bytes.TrimSpace(raw)
	if len(t) == 0 || bytes.Equal(t, []byte("null")) {
		return false
	}
	if t[0] == '"' {
		return decodeJSONStringSlice(t) != ""
	}
	return true
}

func (s *sseInspector) parseResponsesPayload(payload []byte) {
	if s.sawRealDecode && s.respID != "" {
		switch s.currentEvent {
		case "response.output_text.delta",
			"response.reasoning_text.delta",
			"response.reasoning_summary_text.delta",
			"response.function_call_arguments.delta",
			"response.output_text.done",
			"response.reasoning_text.done",
			"response.reasoning_summary_text.done",
			"response.function_call_arguments.done",
			"response.content_part.added",
			"response.content_part.done",
			"response.output_item.added",
			"response.output_item.done",
			"tensorfold.progress":
			return
		case "":
			if !bytes.Contains(payload, []byte(`"response.completed"`)) &&
				!bytes.Contains(payload, []byte(`"response.incomplete"`)) &&
				!bytes.Contains(payload, []byte(`"response.failed"`)) &&
				!bytes.Contains(payload, []byte(`"error"`)) &&
				!bytes.Contains(payload, []byte(`"usage"`)) {
				return
			}
		}
	}

	var frame responsesSSEFrame
	if err := json.Unmarshal(payload, &frame); err != nil {
		return
	}
	evType := frame.Type
	if evType == "" {
		evType = s.currentEvent
	}
	if frame.Response != nil && frame.Response.ID != "" {
		s.respID = frame.Response.ID
	}
	if isNonNullJSON(frame.Error) || (frame.Response != nil && (isNonNullJSON(frame.Response.Error) || frame.Response.Status == "failed")) {
		s.sawSSEError = true
	}

	switch evType {
	case "response.created", "response.in_progress":
		return
	case "response.output_text.delta",
		"response.reasoning_text.delta",
		"response.reasoning_summary_text.delta",
		"response.function_call_arguments.delta":
		if isNonEmptyResponsesDelta(frame.Delta) {
			s.sawRealDecode = true
		}
	case "response.completed", "response.incomplete":
		s.sawRealDecode = true
		s.sawRespCompleted = true
		s.sawDone = true
		if frame.Response != nil && frame.Response.Usage != nil {
			if u, ok := normalizeResponsesUsage(frame.Response.Usage); ok {
				s.usage = u
				s.hasUsage = true
				s.promptTokens = u.promptTokens
			}
		}
	case "response.failed", "error":
		s.sawSSEError = true
		s.sawDone = true
	}
}

func extractUsageJSON(raw []byte) (parsedUsage, bool) {
	var env usageEnvelope
	if err := json.Unmarshal(raw, &env); err != nil || env.Usage == nil {
		return parsedUsage{}, false
	}
	return normalizeUsageFields(env.Usage)
}

func normalizeUsageFields(u *usageFields) (parsedUsage, bool) {
	cached := 0
	if u.PromptCacheHitTokens != nil {
		cached = *u.PromptCacheHitTokens
	} else if u.PromptTokensDetails != nil {
		cached = u.PromptTokensDetails.CachedTokens
	}
	if u.PromptTokens == 0 && u.CompletionTokens == 0 && cached == 0 {
		return parsedUsage{}, false
	}
	return parsedUsage{
		promptTokens:     u.PromptTokens,
		cachedTokens:     cached,
		completionTokens: u.CompletionTokens,
	}, true
}

func extractAnthropicUsageJSON(raw []byte) (parsedUsage, bool) {
	var env anthropicNonStreamEnvelope
	if err := json.Unmarshal(raw, &env); err != nil || env.Usage == nil {
		return parsedUsage{}, false
	}
	u := env.Usage
	var inTok, cacheRead, cacheMake, outTok int
	if u.InputTokens != nil {
		inTok = *u.InputTokens
	}
	if u.CacheReadInputTokens != nil {
		cacheRead = *u.CacheReadInputTokens
	}
	if u.CacheCreationInputTokens != nil {
		cacheMake = *u.CacheCreationInputTokens
	}
	if u.OutputTokens != nil {
		outTok = *u.OutputTokens
	}
	prompt := inTok + cacheRead + cacheMake
	if prompt == 0 && cacheRead == 0 && outTok == 0 {
		return parsedUsage{}, false
	}
	return parsedUsage{
		promptTokens:     prompt,
		cachedTokens:     cacheRead,
		completionTokens: outTok,
	}, true
}

func normalizeResponsesUsage(u *responsesUsageFields) (parsedUsage, bool) {
	if u == nil {
		return parsedUsage{}, false
	}
	cached := 0
	if u.InputTokensDetails != nil {
		cached = u.InputTokensDetails.CachedTokens
	}
	if u.InputTokens == 0 && u.OutputTokens == 0 && cached == 0 {
		return parsedUsage{}, false
	}
	return parsedUsage{
		promptTokens:     u.InputTokens,
		cachedTokens:     cached,
		completionTokens: u.OutputTokens,
	}, true
}

func extractResponsesMetaJSON(raw []byte) responsesMeta {
	var env responsesNonStreamEnvelope
	if err := json.Unmarshal(raw, &env); err != nil {
		return responsesMeta{}
	}
	meta := responsesMeta{
		id:     env.ID,
		failed: env.Status == "failed" || isNonNullJSON(env.Error),
	}
	if env.Usage != nil {
		if u, ok := normalizeResponsesUsage(env.Usage); ok {
			meta.usage = u
			meta.hasUsage = true
		}
	}
	return meta
}

func extractTopLevelJSONID(raw []byte) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return ""
	}
	var out string
	sc := jsonScanner{data: trimmed}
	sc.scanObject(func(key, val []byte) bool {
		if string(key) == "id" {
			out = decodeJSONStringSlice(val)
			return false
		}
		return true
	})
	return out
}
