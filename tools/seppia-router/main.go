package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

func parseBackends(raw string) ([]BackendConfig, error) {
	parts := strings.Split(raw, ",")
	seen := make(map[string]bool)
	out := make([]BackendConfig, 0, len(parts))

	for _, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		eq := strings.IndexByte(part, '=')
		if eq <= 0 || eq == len(part)-1 {
			return nil, fmt.Errorf("invalid backend entry %q: expected name=url", part)
		}
		name := strings.TrimSpace(part[:eq])
		rawURL := strings.TrimRight(strings.TrimSpace(part[eq+1:]), "/")
		if name == "" {
			return nil, fmt.Errorf("invalid backend entry %q: empty name", part)
		}
		if seen[name] {
			return nil, fmt.Errorf("duplicate backend name %q", name)
		}
		parsed, err := url.Parse(rawURL)
		if err != nil || (parsed.Scheme != "http" && parsed.Scheme != "https") || parsed.Host == "" {
			return nil, fmt.Errorf("invalid backend URL %q for %q", rawURL, name)
		}
		seen[name] = true
		out = append(out, BackendConfig{
			Name: name,
			URL:  rawURL,
		})
	}
	if len(out) == 0 {
		return nil, errors.New("--backends is required (e.g. gpu0=http://127.0.0.1:18090,gpu1=http://127.0.0.1:18091)")
	}
	return out, nil
}

func main() {
	cfg := DefaultConfig()
	var backendsRaw string

	flag.StringVar(&cfg.Listen, "listen", cfg.Listen, "HTTP listen address")
	flag.StringVar(&backendsRaw, "backends", "", "comma-separated backends as name=url (e.g. gpu0=http://127.0.0.1:18090,gpu1=http://127.0.0.1:18091)")
	flag.StringVar(&cfg.StateFile, "state-file", "", "optional JSON path to persist SSD-parked affinity table")
	flag.IntVar(&cfg.ShortSpillTokens, "short-spill-tokens", cfg.ShortSpillTokens, "spill busy affinity prompts shorter than this est token count to an idle GPU")
	flag.IntVar(&cfg.LongAffinityTokens, "long-affinity-tokens", cfg.LongAffinityTokens, "minimum matched prefix est tokens to prefer waiting on a busy affinity GPU")
	flag.IntVar(&cfg.MaxAffinityQueue, "max-affinity-queue", cfg.MaxAffinityQueue, "spill saturated affinity GPU when queued requests behind active batch slots >= this threshold and another GPU is idle")
	flag.IntVar(&cfg.MaxConcurrentSSDRestores, "max-concurrent-ssd-restores", cfg.MaxConcurrentSSDRestores, "max concurrent >=65536 est-token SSD-parked restores per backend host")
	flag.IntVar(&cfg.MaxBodyMB, "max-body-mb", cfg.MaxBodyMB, "maximum request body size in MiB")
	flag.DurationVar(&cfg.HealthInterval, "health-interval", cfg.HealthInterval, "backend /health polling interval")
	flag.DurationVar(&cfg.RequestTimeout, "request-timeout", cfg.RequestTimeout, "upstream chat completion timeout (0 = unlimited)")
	flag.IntVar(&cfg.MaxPrefixesPerWorker, "max-prefixes-per-worker", cfg.MaxPrefixesPerWorker, "LRU capacity of SSD-parked prefixes per worker")
	flag.IntVar(&cfg.MaxResponseOwners, "max-response-owners", cfg.MaxResponseOwners, "LRU capacity of OpenAI Responses owner table")
	flag.Parse()

	logger := log.New(os.Stderr, "[seppia-router] ", log.LstdFlags|log.LUTC)

	backends, err := parseBackends(backendsRaw)
	if err != nil {
		logger.Fatalf("config error: %v", err)
	}
	cfg.Backends = backends

	router, err := NewRouter(cfg, logger)
	if err != nil {
		logger.Fatalf("router init error: %v", err)
	}

	probeCtx, probeCancel := context.WithTimeout(context.Background(), 3*time.Second)
	router.ProbeAll(probeCtx)
	probeCancel()
	router.StartHealthLoop()

	proxy := NewProxy(router, cfg, logger)

	srv := &http.Server{
		Addr:              cfg.Listen,
		Handler:           proxy,
		ReadHeaderTimeout: 30 * time.Second,
		IdleTimeout:       120 * time.Second,
	}

	errCh := make(chan error, 1)
	go func() {
		logger.Printf("listening on %s with %d backends (short_spill=%d long_affinity=%d max_queue=%d ssd_sem=%d max_body_mb=%d timeout=%s max_prefixes=%d)",
			cfg.Listen, len(cfg.Backends), cfg.ShortSpillTokens, cfg.LongAffinityTokens,
			cfg.MaxAffinityQueue, cfg.MaxConcurrentSSDRestores, cfg.MaxBodyMB, cfg.RequestTimeout, cfg.MaxPrefixesPerWorker)
		if serveErr := srv.ListenAndServe(); serveErr != nil && !errors.Is(serveErr, http.ErrServerClosed) {
			errCh <- serveErr
		}
		close(errCh)
	}()

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)

	select {
	case sig := <-sigCh:
		logger.Printf("received signal %s, shutting down...", sig)
	case serveErr := <-errCh:
		if serveErr != nil {
			logger.Printf("server error: %v", serveErr)
		}
	}

	shutdownCtx, shutdownCancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer shutdownCancel()
	if err := srv.Shutdown(shutdownCtx); err != nil {
		logger.Printf("warn: http server shutdown error: %v", err)
	}
	proxy.CloseIdleConnections()
	if err := router.Close(); err != nil {
		logger.Printf("warn: router close/state flush error: %v", err)
	}
	logger.Printf("shutdown complete")
}
