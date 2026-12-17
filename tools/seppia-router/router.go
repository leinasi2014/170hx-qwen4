package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	ssdRestoreMinTokens     = 65536
	minInflightPrefixTokens = 2048
	maxInflightPrefixHashes = 16
	healthFailThreshold     = 2
)

var (
	ErrNoHealthyWorkers         = errors.New("no healthy backend workers available")
	ErrResponseOwnerUnavailable = errors.New("response owner worker is unavailable")
)

type BackendConfig struct {
	Name string
	URL  string
}

type Config struct {
	Listen                   string
	Backends                 []BackendConfig
	StateFile                string
	ShortSpillTokens         int
	LongAffinityTokens       int
	MaxAffinityQueue         int
	MaxConcurrentSSDRestores int
	MaxBodyMB                int
	HealthInterval           time.Duration
	RequestTimeout           time.Duration
	MaxPrefixesPerWorker     int
	MaxResponseOwners        int
}

func DefaultConfig() Config {
	return Config{
		Listen:                   "0.0.0.0:8099",
		ShortSpillTokens:         8192,
		LongAffinityTokens:       16384,
		MaxAffinityQueue:         2,
		MaxConcurrentSSDRestores: 2,
		MaxBodyMB:                256,
		HealthInterval:           1 * time.Second,
		RequestTimeout:           0, // 0 = unlimited total streaming duration
		MaxPrefixesPerWorker:     2048,
		MaxResponseOwners:        2048,
	}
}

type Selection struct {
	Worker         *Worker
	Route          RouteReason
	MatchedTokens  int
	InflightHashes []string
}

type Router struct {
	cfg       Config
	startedAt time.Time
	logger    *log.Logger

	mu         sync.Mutex
	workers    []*Worker
	seq        uint64
	respOwners *RespOwnerLRU

	// Telemetry (protected by mu except active atomic):
	totalRequests         uint64
	routeCounts           map[RouteReason]uint64
	promptTokensTotal     uint64
	cachedTokensTotal     uint64
	completionTokensTotal uint64
	ssdRestoresTotal      uint64
	clientCancels         uint64
	saveTriggers          uint64
	ssdRestoresActive     atomic.Int64

	ssdRestoreSems map[string]chan struct{}
	healthClient   *http.Client

	saveMu     sync.Mutex
	saveCh     chan struct{}
	saveWg     sync.WaitGroup
	healthWg   sync.WaitGroup
	stopCtx    context.Context
	stopCancel context.CancelFunc
	stopCh     chan struct{}
	stopOnce   sync.Once
}

func backendHostKey(rawURL string) string {
	if u, err := url.Parse(rawURL); err == nil {
		if h := strings.ToLower(strings.TrimSpace(u.Hostname())); h != "" {
			return h
		}
	}
	return rawURL
}

func NewRouter(cfg Config, logger *log.Logger) (*Router, error) {
	if len(cfg.Backends) == 0 {
		return nil, errors.New("at least one backend is required")
	}
	if cfg.MaxPrefixesPerWorker <= 0 {
		cfg.MaxPrefixesPerWorker = 2048
	}
	if cfg.MaxResponseOwners <= 0 {
		cfg.MaxResponseOwners = 2048
	}
	if cfg.MaxAffinityQueue <= 0 {
		cfg.MaxAffinityQueue = 2
	}
	if cfg.MaxConcurrentSSDRestores <= 0 {
		cfg.MaxConcurrentSSDRestores = 2
	}
	if cfg.MaxBodyMB <= 0 {
		cfg.MaxBodyMB = 256
	}
	if cfg.HealthInterval <= 0 {
		cfg.HealthInterval = 1 * time.Second
	}
	if cfg.RequestTimeout < 0 {
		cfg.RequestTimeout = 0
	}

	workers := make([]*Worker, len(cfg.Backends))
	ssdRestoreSems := make(map[string]chan struct{}, len(cfg.Backends))
	for i, b := range cfg.Backends {
		hostKey := backendHostKey(b.URL)
		if _, ok := ssdRestoreSems[hostKey]; !ok {
			ssdRestoreSems[hostKey] = make(chan struct{}, cfg.MaxConcurrentSSDRestores)
		}
		workers[i] = &Worker{
			Index:            i,
			Name:             b.Name,
			BaseURL:          b.URL,
			HostKey:          hostKey,
			healthy:          true,
			remoteMaxBatch:   1,
			inflightPrefixes: make(map[string]int),
			ssdParked:        NewParkedLRU(cfg.MaxPrefixesPerWorker),
		}
	}

	healthMaxIdle := len(workers) * 2
	if healthMaxIdle < 8 {
		healthMaxIdle = 8
	}
	stopCtx, stopCancel := context.WithCancel(context.Background())

	r := &Router{
		cfg:            cfg,
		startedAt:      time.Now(),
		logger:         logger,
		workers:        workers,
		respOwners:     NewRespOwnerLRU(cfg.MaxResponseOwners),
		routeCounts:    make(map[RouteReason]uint64),
		ssdRestoreSems: ssdRestoreSems,
		healthClient: &http.Client{
			Timeout: 2 * time.Second,
			Transport: &http.Transport{
				MaxIdleConns:        healthMaxIdle,
				MaxIdleConnsPerHost: 1,
				IdleConnTimeout:     3 * time.Second,
				DisableCompression:  true,
			},
		},
		stopCtx:    stopCtx,
		stopCancel: stopCancel,
		stopCh:     make(chan struct{}),
	}

	if cfg.StateFile != "" {
		if err := r.loadStateFile(); err != nil {
			r.logf("warn: could not load state file %q: %v", cfg.StateFile, err)
		}
		r.saveCh = make(chan struct{}, 1)
		r.saveWg.Add(1)
		go r.stateSaverLoop()
	}

	return r, nil
}

func (r *Router) logf(format string, args ...any) {
	if r.logger != nil {
		r.logger.Printf(format, args...)
	}
}

func (r *Router) WorkerCount() int {
	return len(r.workers)
}

func (r *Router) StartHealthLoop() {
	r.healthWg.Add(1)
	go func() {
		defer r.healthWg.Done()
		ticker := time.NewTicker(r.cfg.HealthInterval)
		defer ticker.Stop()
		for {
			select {
			case <-ticker.C:
				ctx, cancel := context.WithTimeout(r.stopCtx, 2*time.Second)
				r.ProbeAll(ctx)
				cancel()
			case <-r.stopCh:
				return
			}
		}
	}()
}

// Close stops background goroutines and performs one synchronous atomic state flush.
func (r *Router) Close() error {
	var saveErr error
	r.stopOnce.Do(func() {
		r.stopCancel()
		close(r.stopCh)
		r.healthWg.Wait()
		r.saveWg.Wait()
		r.healthClient.CloseIdleConnections()
		if r.cfg.StateFile != "" {
			saveErr = r.SaveState()
		}
	})
	return saveErr
}

func (r *Router) touchLocked(w *Worker) {
	w.lastActiveAt = time.Now()
	r.seq++
	w.lastActiveSeq = r.seq
}

func (r *Router) workerByNameLocked(name string) *Worker {
	for _, w := range r.workers {
		if w.Name == name {
			return w
		}
	}
	return nil
}

func collectInflightPrefixHashes(fp Fingerprint) []string {
	n := len(fp.Prefixes)
	if n == 0 {
		return nil
	}
	qualStart := -1
	for i := 0; i < n; i++ {
		if fp.Prefixes[i].EstTokens >= minInflightPrefixTokens {
			qualStart = i
			break
		}
	}
	if qualStart < 0 {
		return nil
	}
	count := n - qualStart
	if count <= maxInflightPrefixHashes {
		out := make([]string, count)
		for i := 0; i < count; i++ {
			out[i] = fp.Prefixes[qualStart+i].Hash
		}
		return out
	}
	// Preserve first qualifying root checkpoint plus the last 15 deepest checkpoints.
	out := make([]string, maxInflightPrefixHashes)
	out[0] = fp.Prefixes[qualStart].Hash
	tailStart := n - (maxInflightPrefixHashes - 1)
	for i := 0; i < maxInflightPrefixHashes-1; i++ {
		out[1+i] = fp.Prefixes[tailStart+i].Hash
	}
	return out
}

// Select chooses the best healthy worker for fp and atomically increments its inFlight count
// and active inflightPrefixes refcounts. Caller must invoke Release or ReleaseReservation when done.
func (r *Router) Select(fp Fingerprint, exclude map[string]bool) (Selection, error) {
	r.mu.Lock()
	defer r.mu.Unlock()

	healthy := make([]*Worker, 0, len(r.workers))
	for _, w := range r.workers {
		if !w.healthy {
			continue
		}
		if exclude != nil && exclude[w.Name] {
			continue
		}
		healthy = append(healthy, w)
	}
	if len(healthy) == 0 {
		return Selection{}, ErrNoHealthyWorkers
	}

	reserve := func(w *Worker, reason RouteReason, matched int) Selection {
		w.inFlight++
		w.stateSeq++
		hashes := collectInflightPrefixHashes(fp)
		for _, h := range hashes {
			w.inflightPrefixes[h]++
		}
		r.touchLocked(w)
		return Selection{
			Worker:         w,
			Route:          reason,
			MatchedTokens:  matched,
			InflightHashes: hashes,
		}
	}

	// Priority 0: Stateful OpenAI Responses previous_response_id hard-pin.
	// Only the owning worker holds the in-memory ResponseStore chain, so never spill
	// to another GPU even if busy or short prompt.
	if fp.PreviousResponseID != "" {
		if entry, ok := r.respOwners.Get(fp.PreviousResponseID); ok {
			owner := r.workerByNameLocked(entry.WorkerName)
			if owner != nil && owner.healthy && (exclude == nil || !exclude[owner.Name]) {
				matched := entry.EstTokens
				if fp.TotalEstTokens > matched {
					matched = fp.TotalEstTokens
				}
				return reserve(owner, RouteRespPin, matched), nil
			}
			return Selection{}, ErrResponseOwnerUnavailable
		}
	}

	if !fp.Empty() {
		// Priority 1: VRAM-Hot + In-Flight cooperative prefix match (longest prefix first).
		var (
			bestVRAM       *Worker
			bestVRAMInVRAM bool
			bestVRAMTokens int
		)
		for i := len(fp.Prefixes) - 1; i >= 0; i-- {
			hash := fp.Prefixes[i].Hash
			est := fp.Prefixes[i].EstTokens
			for _, w := range healthy {
				inVRAM := w.vramHotContainsLocked(hash)
				inInflight := !inVRAM && w.hasFreeSlotLocked() && w.inflightPrefixes[hash] > 0
				if !inVRAM && !inInflight {
					continue
				}
				if bestVRAM == nil || betterHotCandidate(w, inVRAM, bestVRAM, bestVRAMInVRAM) {
					bestVRAM = w
					bestVRAMInVRAM = inVRAM
					bestVRAMTokens = est
				}
			}
			if bestVRAM != nil {
				break
			}
		}

		// Priority 2: SSD-Parked scan. Skip when bestVRAM already covers the prompt within ShortSpillTokens.
		var (
			bestFree       *Worker
			bestFreeIdx    = -1
			bestFreeTokens int
			bestFreeUsed   time.Time

			bestAny       *Worker
			bestAnyIdx    = -1
			bestAnyTokens int
			bestAnyUsed   time.Time
		)
		needSSDScan := bestVRAM == nil ||
			(fp.TotalEstTokens >= r.cfg.LongAffinityTokens && fp.TotalEstTokens > bestVRAMTokens+r.cfg.ShortSpillTokens)
		if needSSDScan {
			for i := len(fp.Prefixes) - 1; i >= 0; i-- {
				hash := fp.Prefixes[i].Hash
				est := fp.Prefixes[i].EstTokens
				for _, w := range healthy {
					entry, ok := w.ssdParked.Peek(hash)
					if !ok {
						continue
					}
					matched := est
					if entry.EstTokens > matched {
						matched = entry.EstTokens
					}
					if w.hasFreeSlotLocked() {
						if bestFree == nil ||
							i > bestFreeIdx ||
							(i == bestFreeIdx && betterSSDCandidate(w, entry.LastUsed, bestFree, bestFreeUsed)) {
							bestFree = w
							bestFreeIdx = i
							bestFreeTokens = matched
							bestFreeUsed = entry.LastUsed
						}
					}
					if bestAny == nil ||
						i > bestAnyIdx ||
						(i == bestAnyIdx && betterSSDCandidate(w, entry.LastUsed, bestAny, bestAnyUsed)) {
						bestAny = w
						bestAnyIdx = i
						bestAnyTokens = matched
						bestAnyUsed = entry.LastUsed
					}
				}
				// Short-circuit once a free-slot SSD match exists at the longest matching prefix level.
				if bestFree != nil {
					break
				}
			}
		}

		// Resolve actionable SSD choice (if any).
		var (
			ssdWorker *Worker
			ssdRoute  RouteReason
			ssdTokens int
		)
		if bestFree != nil {
			if bestAny != nil && bestAny != bestFree &&
				bestFreeTokens < r.cfg.LongAffinityTokens &&
				bestAnyTokens >= r.cfg.LongAffinityTokens &&
				bestAnyTokens > bestFreeTokens &&
				fp.TotalEstTokens >= r.cfg.ShortSpillTokens &&
				bestAny.queuedLocked() < r.cfg.MaxAffinityQueue {
				ssdWorker = bestAny
				ssdRoute = RouteSSDParkedWait
				ssdTokens = bestAnyTokens
			} else {
				ssdWorker = bestFree
				ssdRoute = RouteSSDParked
				ssdTokens = bestFreeTokens
			}
		} else if bestAny != nil &&
			fp.TotalEstTokens >= r.cfg.ShortSpillTokens &&
			bestAnyTokens >= r.cfg.LongAffinityTokens &&
			bestAny.queuedLocked() < r.cfg.MaxAffinityQueue {
			ssdWorker = bestAny
			ssdRoute = RouteSSDParkedWait
			ssdTokens = bestAnyTokens
		}

		// Longer SSD-parked match beats a much shorter VRAM-hot match.
		if bestVRAM != nil {
			if ssdWorker != nil &&
				ssdTokens >= r.cfg.LongAffinityTokens &&
				ssdTokens > bestVRAMTokens+r.cfg.ShortSpillTokens {
				return reserve(ssdWorker, ssdRoute, ssdTokens), nil
			}
			if bestVRAM.hasFreeSlotLocked() {
				return reserve(bestVRAM, RouteVRAMHot, bestVRAMTokens), nil
			}
			idleAlt := r.pickBestIdleLocked(healthy)
			if fp.TotalEstTokens < r.cfg.ShortSpillTokens {
				if idleAlt != nil {
					return reserve(idleAlt, RouteSpillShort, bestVRAMTokens), nil
				}
				return reserve(r.pickLeastLoadedLocked(healthy), RouteLeastLoaded, 0), nil
			}
			if bestVRAMTokens >= r.cfg.LongAffinityTokens && bestVRAM.queuedLocked() < r.cfg.MaxAffinityQueue {
				return reserve(bestVRAM, RouteVRAMHotWait, bestVRAMTokens), nil
			}
			if idleAlt != nil {
				return reserve(idleAlt, RouteSpillBusy, bestVRAMTokens), nil
			}
			return reserve(r.pickLeastLoadedLocked(healthy), RouteLeastLoaded, 0), nil
		}

		if ssdWorker != nil {
			return reserve(ssdWorker, ssdRoute, ssdTokens), nil
		}
		if bestAny != nil {
			idleAlt := r.pickBestIdleLocked(healthy)
			if fp.TotalEstTokens < r.cfg.ShortSpillTokens {
				if idleAlt != nil {
					return reserve(idleAlt, RouteSpillShort, bestAnyTokens), nil
				}
				return reserve(r.pickLeastLoadedLocked(healthy), RouteLeastLoaded, 0), nil
			}
			if idleAlt != nil {
				return reserve(idleAlt, RouteSpillBusy, bestAnyTokens), nil
			}
			return reserve(r.pickLeastLoadedLocked(healthy), RouteLeastLoaded, 0), nil
		}
	}

	// Priority 3: New session / no match -> truly idle worker (load == 0) with LRU eviction protection.
	if idle := r.pickBestIdleLocked(healthy); idle != nil {
		return reserve(idle, RouteIdleLRU, 0), nil
	}

	// Priority 4: No truly idle worker -> worker with free batch slot / least loaded, tie-break LRU.
	return reserve(r.pickLeastLoadedLocked(healthy), RouteLeastLoaded, 0), nil
}

func (r *Router) pickLeastLoadedLocked(healthy []*Worker) *Worker {
	best := healthy[0]
	for _, w := range healthy[1:] {
		if betterLeastLoaded(w, best) {
			best = w
		}
	}
	return best
}

func betterHotCandidate(a *Worker, aInVRAM bool, b *Worker, bInVRAM bool) bool {
	aFree := a.hasFreeSlotLocked()
	bFree := b.hasFreeSlotLocked()
	if aFree != bFree {
		return aFree
	}
	if aFree {
		aLoad := a.loadLocked()
		bLoad := b.loadLocked()
		if aLoad != bLoad {
			return aLoad < bLoad
		}
		if aInVRAM != bInVRAM {
			return aInVRAM
		}
	} else {
		aQueued := a.queuedLocked()
		bQueued := b.queuedLocked()
		if aQueued != bQueued {
			return aQueued < bQueued
		}
		aLoad := a.loadLocked()
		bLoad := b.loadLocked()
		if aLoad != bLoad {
			return aLoad < bLoad
		}
	}
	if a.lastActiveSeq != b.lastActiveSeq {
		return a.lastActiveSeq > b.lastActiveSeq
	}
	return a.Index < b.Index
}

func betterSSDCandidate(a *Worker, aUsed time.Time, b *Worker, bUsed time.Time) bool {
	aFree := a.hasFreeSlotLocked()
	bFree := b.hasFreeSlotLocked()
	if aFree != bFree {
		return aFree
	}
	if aFree {
		aLoad := a.loadLocked()
		bLoad := b.loadLocked()
		if aLoad != bLoad {
			return aLoad < bLoad
		}
	} else {
		aQueued := a.queuedLocked()
		bQueued := b.queuedLocked()
		if aQueued != bQueued {
			return aQueued < bQueued
		}
		aLoad := a.loadLocked()
		bLoad := b.loadLocked()
		if aLoad != bLoad {
			return aLoad < bLoad
		}
	}
	if !aUsed.Equal(bUsed) {
		return aUsed.After(bUsed)
	}
	return a.Index < b.Index
}

func betterLeastLoaded(a, b *Worker) bool {
	aFree := a.hasFreeSlotLocked()
	bFree := b.hasFreeSlotLocked()
	if aFree != bFree {
		return aFree
	}
	if !aFree {
		aQueued := a.queuedLocked()
		bQueued := b.queuedLocked()
		if aQueued != bQueued {
			return aQueued < bQueued
		}
	}
	aLoad := a.loadLocked()
	bLoad := b.loadLocked()
	if aLoad != bLoad {
		return aLoad < bLoad
	}
	aFreeVRAM := a.hasFreeVRAMSlotLocked()
	bFreeVRAM := b.hasFreeVRAMSlotLocked()
	if aFreeVRAM != bFreeVRAM {
		return aFreeVRAM
	}
	if a.lastActiveSeq != b.lastActiveSeq {
		return a.lastActiveSeq < b.lastActiveSeq
	}
	return a.Index < b.Index
}

// pickBestIdleLocked selects a truly idle worker (load == 0), preferring one with
// a free VRAM slot (no eviction) and fewer occupied VRAM slots first, then oldest lastActiveSeq (LRU).
func (r *Router) pickBestIdleLocked(healthy []*Worker) *Worker {
	var best *Worker
	for _, w := range healthy {
		if !w.isIdleLocked() {
			continue
		}
		if best == nil {
			best = w
			continue
		}
		wFreeVRAM := w.hasFreeVRAMSlotLocked()
		bFreeVRAM := best.hasFreeVRAMSlotLocked()
		if wFreeVRAM != bFreeVRAM {
			if wFreeVRAM {
				best = w
			}
			continue
		}
		if wFreeVRAM && len(w.vramSlots) != len(best.vramSlots) {
			if len(w.vramSlots) < len(best.vramSlots) {
				best = w
			}
			continue
		}
		if w.lastActiveSeq != best.lastActiveSeq {
			if w.lastActiveSeq < best.lastActiveSeq {
				best = w
			}
			continue
		}
		if w.Index < best.Index {
			best = w
		}
	}
	return best
}

func (r *Router) ssdSemForWorker(w *Worker) chan struct{} {
	if w != nil {
		if sem, ok := r.ssdRestoreSems[w.HostKey]; ok {
			return sem
		}
	}
	for _, sem := range r.ssdRestoreSems {
		return sem
	}
	return nil
}

func (r *Router) makeSSDRestoreReleaser(sem chan struct{}) func() {
	r.ssdRestoresActive.Add(1)
	var once sync.Once
	return func() {
		once.Do(func() {
			r.ssdRestoresActive.Add(-1)
			<-sem
		})
	}
}

func (r *Router) RecordSSDRestore() {
	r.mu.Lock()
	r.ssdRestoresTotal++
	r.mu.Unlock()
}

// TryAcquireSSDRestore attempts a non-blocking acquire of an SSD restore slot for w's host.
func (r *Router) TryAcquireSSDRestore(w *Worker) (func(), bool) {
	sem := r.ssdSemForWorker(w)
	select {
	case sem <- struct{}{}:
		return r.makeSSDRestoreReleaser(sem), true
	default:
		return nil, false
	}
}

// AcquireSSDRestore acquires a concurrency slot for large (>=64K est token)
// idle SSD-parked restores on w's host, respecting ctx cancellation.
func (r *Router) AcquireSSDRestore(ctx context.Context, w *Worker) (func(), error) {
	sem := r.ssdSemForWorker(w)
	select {
	case sem <- struct{}{}:
		return r.makeSSDRestoreReleaser(sem), nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// demoteVRAMSlotLocked removes slot idx from w.vramSlots and parks a bounded checkpoint
// subset (if maxEstTokens >= 1024) into w.ssdParked. Caller must hold r.mu.
func (r *Router) demoteVRAMSlotLocked(w *Worker, idx int, now time.Time) bool {
	if idx < 0 || idx >= len(w.vramSlots) {
		return false
	}
	slot := w.vramSlots[idx]
	copy(w.vramSlots[idx:], w.vramSlots[idx+1:])
	w.vramSlots[len(w.vramSlots)-1] = vramSlot{}
	w.vramSlots = w.vramSlots[:len(w.vramSlots)-1]

	ckpts := selectDemoteCheckpoints(slot.prefixes, slot.rootHash)
	for _, item := range ckpts {
		w.ssdParked.Put(item.hash, item.tok, now)
	}
	return len(ckpts) > 0
}

// demoteAllVRAMSlotsLocked demotes every active VRAM slot on w into w.ssdParked
// (oldest -> newest so most-recent slot remains MRU) and clears w.vramSlots.
func (r *Router) demoteAllVRAMSlotsLocked(w *Worker, now time.Time) bool {
	if len(w.vramSlots) == 0 {
		return false
	}
	slots := w.vramSlots
	w.vramSlots = nil
	if len(slots) > 1 {
		sort.Slice(slots, func(i, j int) bool {
			return slots[i].lastUsedSeq < slots[j].lastUsedSeq
		})
	}
	parkedAny := false
	for si := range slots {
		ckpts := selectDemoteCheckpoints(slots[si].prefixes, slots[si].rootHash)
		for _, item := range ckpts {
			w.ssdParked.Put(item.hash, item.tok, now)
		}
		if len(ckpts) > 0 {
			parkedAny = true
		}
	}
	if parkedAny {
		r.triggerAsyncSaveLocked()
	}
	return parkedAny
}

func (r *Router) evictExcessVRAMSlotsLocked(w *Worker, now time.Time) bool {
	maxSlots := w.effectiveMaxBatchLocked()
	demotedAny := false
	for len(w.vramSlots) > maxSlots {
		lruIdx := 0
		for i := 1; i < len(w.vramSlots); i++ {
			if w.vramSlots[i].lastUsedSeq < w.vramSlots[lruIdx].lastUsedSeq {
				lruIdx = i
			}
		}
		if r.demoteVRAMSlotLocked(w, lruIdx, now) {
			demotedAny = true
		}
	}
	return demotedAny
}

// CommitSession promotes fp's prefix hashes into w.vramSlots, updating an existing
// matching branch slot in-place or appending a new slot and demoting only the LRU
// slot into w.ssdParked when len(w.vramSlots) > effectiveMaxBatchLocked().
func (r *Router) CommitSession(w *Worker, fp Fingerprint) {
	if fp.Empty() {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.commitSessionLocked(w, fp)
}

func (r *Router) commitSessionLocked(w *Worker, fp Fingerprint) {
	newRoot := fp.RootHash()
	newLeaf := fp.DeepestHash()
	now := time.Now()
	stateDirty := false
	r.touchLocked(w)
	slotSeq := w.lastActiveSeq

	if idx, extendsLeaf := w.matchVRAMSlotLocked(fp); idx >= 0 {
		slot := &w.vramSlots[idx]
		slot.lastUsedSeq = slotSeq
		if extendsLeaf || slot.leafHash == "" {
			slot.leafHash = newLeaf
		}
		for _, p := range fp.Prefixes {
			if prev, ok := slot.prefixes[p.Hash]; !ok || p.EstTokens > prev {
				slot.prefixes[p.Hash] = p.EstTokens
			}
			if _, inSSD := w.ssdParked.Peek(p.Hash); inSSD {
				w.ssdParked.Delete(p.Hash)
				stateDirty = true
			}
		}
		if !slot.persisted && fp.TotalEstTokens >= minParkDemoteTokens {
			slot.persisted = true
			stateDirty = true
		}
		if r.evictExcessVRAMSlotsLocked(w, now) {
			stateDirty = true
		}
		if stateDirty {
			r.triggerAsyncSaveLocked()
		}
		return
	}

	prefixes := make(map[string]int, len(fp.Prefixes))
	for _, p := range fp.Prefixes {
		if prev, ok := prefixes[p.Hash]; !ok || p.EstTokens > prev {
			prefixes[p.Hash] = p.EstTokens
		}
		if _, inSSD := w.ssdParked.Peek(p.Hash); inSSD {
			w.ssdParked.Delete(p.Hash)
			stateDirty = true
		}
	}
	persisted := fp.TotalEstTokens >= minParkDemoteTokens
	w.vramSlots = append(w.vramSlots, vramSlot{
		rootHash:    newRoot,
		leafHash:    newLeaf,
		prefixes:    prefixes,
		lastUsedSeq: slotSeq,
		persisted:   persisted,
	})
	if persisted {
		stateDirty = true
	}
	if r.evictExcessVRAMSlotsLocked(w, now) {
		stateDirty = true
	}
	if stateDirty {
		r.triggerAsyncSaveLocked()
	}
}

// CommitPinnedResponse updates VRAM-hot bookkeeping after a chained
// previous_response_id turn completes on its pinned worker without evicting the
// chain's existing VRAM slot (since delta turns only carry new input items).
func (r *Router) CommitPinnedResponse(w *Worker, prevRespID string, fp Fingerprint) {
	r.mu.Lock()
	defer r.mu.Unlock()

	r.touchLocked(w)
	slotSeq := w.lastActiveSeq

	parent, hasParent := r.respOwners.Peek(prevRespID)
	if hasParent && parent.RootHash != "" {
		now := time.Now()
		stateDirty := false
		est := parent.EstTokens + fp.TotalEstTokens
		if est <= 0 {
			est = parent.EstTokens
		}
		if idx := w.vramHotSlotByRootLocked(parent.RootHash); idx >= 0 {
			slot := &w.vramSlots[idx]
			slot.lastUsedSeq = slotSeq
			if fp.TotalEstTokens > 0 {
				if prev := slot.prefixes[parent.RootHash]; est > prev {
					slot.prefixes[parent.RootHash] = est
				}
			}
			if !slot.persisted && est >= minParkDemoteTokens {
				slot.persisted = true
				stateDirty = true
			}
			if r.evictExcessVRAMSlotsLocked(w, now) {
				stateDirty = true
			}
			if stateDirty {
				r.triggerAsyncSaveLocked()
			}
			return
		}
		persisted := est >= minParkDemoteTokens
		w.vramSlots = append(w.vramSlots, vramSlot{
			rootHash:    parent.RootHash,
			leafHash:    parent.RootHash,
			prefixes:    map[string]int{parent.RootHash: est},
			lastUsedSeq: slotSeq,
			persisted:   persisted,
		})
		if _, inSSD := w.ssdParked.Peek(parent.RootHash); inSSD {
			w.ssdParked.Delete(parent.RootHash)
			stateDirty = true
		}
		if persisted {
			stateDirty = true
		}
		if r.evictExcessVRAMSlotsLocked(w, now) {
			stateDirty = true
		}
		if stateDirty {
			r.triggerAsyncSaveLocked()
		}
	}
}

// LookupResponseOwner returns the owning worker metadata and current health for respID.
func (r *Router) LookupResponseOwner(respID string) (RespOwnerEntry, *Worker, bool, bool) {
	if respID == "" {
		return RespOwnerEntry{}, nil, false, false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	entry, ok := r.respOwners.Peek(respID)
	if !ok {
		return RespOwnerEntry{}, nil, false, false
	}
	wk := r.workerByNameLocked(entry.WorkerName)
	if wk == nil {
		return RespOwnerEntry{}, nil, false, false
	}
	return entry, wk, wk.healthy, true
}

// RegisterResponseOwner records that workerName owns respID. For chained turns
// (prevRespID != ""), it inherits the parent's rootHash and accumulates estTokens.
func (r *Router) RegisterResponseOwner(respID, workerName, prevRespID, rootHash string, deltaEstTokens, actualPromptTokens int) {
	if respID == "" || workerName == "" {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	estTokens := deltaEstTokens
	if prevRespID != "" {
		if parent, ok := r.respOwners.Peek(prevRespID); ok && parent.WorkerName == workerName {
			if parent.RootHash != "" {
				rootHash = parent.RootHash
			}
			estTokens = parent.EstTokens + deltaEstTokens
		}
	}
	if actualPromptTokens > estTokens {
		estTokens = actualPromptTokens
	}
	r.respOwners.Put(RespOwnerEntry{
		RespID:     respID,
		WorkerName: workerName,
		RootHash:   rootHash,
		EstTokens:  estTokens,
		UpdatedAt:  time.Now(),
	})
}

// DeleteResponseOwner removes respID from the response ownership LRU.
func (r *Router) DeleteResponseOwner(respID string) {
	if respID == "" {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.respOwners.Delete(respID)
}

func decrementInflightPrefixesLocked(w *Worker, hashes []string) {
	for _, h := range hashes {
		if c := w.inflightPrefixes[h]; c <= 1 {
			delete(w.inflightPrefixes, h)
		} else {
			w.inflightPrefixes[h] = c - 1
		}
	}
}

// Release finishes an active request on w, clearing stale remoteRunning/remoteRunningSlots/
// remoteWaiting when w.inFlight reaches 0 and bumping stateSeq so stale /health probes
// cannot overwrite live post-drain state.
func (r *Router) Release(w *Worker, inflightHashes ...string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	decrementInflightPrefixesLocked(w, inflightHashes)
	if w.inFlight > 0 {
		w.inFlight--
	}
	w.stateSeq++
	if w.inFlight == 0 {
		w.remoteRunning = false
		w.remoteRunningSlots = 0
		w.remoteWaiting = 0
	}
	r.touchLocked(w)
}

// ReleaseReservation undoes a Select() reservation that never ran to completion on the backend
// (e.g. stepping aside for ssdRestoreSem, 503 queue full, or transport error before response)
// without clearing remote load estimates or altering LRU ordering.
func (r *Router) ReleaseReservation(w *Worker, inflightHashes ...string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	decrementInflightPrefixesLocked(w, inflightHashes)
	if w.inFlight > 0 {
		w.inFlight--
	}
	w.stateSeq++
}

// MarkQueueFull marks w saturated after an upstream 503 queue-full rejection so concurrent
// requests immediately route around w until the next /health tick or local drain.
func (r *Router) MarkQueueFull(w *Worker) {
	r.mu.Lock()
	defer r.mu.Unlock()
	w.stateSeq++
	floor := max(w.remoteMaxQueue, r.cfg.MaxAffinityQueue, 1)
	if w.remoteWaiting < floor {
		w.remoteWaiting = floor
	}
	maxBatch := w.effectiveMaxBatchLocked()
	if w.remoteRunningSlots < maxBatch {
		w.remoteRunningSlots = maxBatch
	}
	w.remoteRunning = true
}

func (r *Router) MarkUnhealthy(w *Worker, reason string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	w.healthy = false
	w.healthFailures = healthFailThreshold
	w.remoteRunning = false
	w.remoteRunningSlots = 0
	w.remoteWaiting = 0
	w.lastHealthErr = reason
}

func (r *Router) recordHealthFailure(w *Worker, reason string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	w.healthFailures++
	w.lastHealthErr = reason
	if w.healthFailures >= healthFailThreshold {
		w.healthy = false
		w.remoteRunning = false
		w.remoteRunningSlots = 0
		w.remoteWaiting = 0
	}
}

func (r *Router) RecordRoute(reason RouteReason) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.totalRequests++
	r.routeCounts[reason]++
}

func (r *Router) RecordUsage(promptTokens, cachedTokens, completionTokens int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if promptTokens > 0 {
		r.promptTokensTotal += uint64(promptTokens)
	}
	if cachedTokens > 0 {
		r.cachedTokensTotal += uint64(cachedTokens)
	}
	if completionTokens > 0 {
		r.completionTokensTotal += uint64(completionTokens)
	}
}

func (r *Router) RecordClientCancel() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.clientCancels++
}

func (r *Router) FirstHealthyWorker() *Worker {
	return r.FirstHealthyWorkerExcluding(nil)
}

func (r *Router) FirstHealthyWorkerExcluding(exclude map[string]bool) *Worker {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, w := range r.workers {
		if !w.healthy {
			continue
		}
		if exclude != nil && exclude[w.Name] {
			continue
		}
		return w
	}
	return nil
}

// LeastLoadedHealthyWorkerExcluding selects the healthy non-excluded worker with
// a free batch slot / lowest effective load (tie-breaking by Index), keeping stateless
// token-count requests off busy GPUs without mutating inference affinity state.
func (r *Router) LeastLoadedHealthyWorkerExcluding(exclude map[string]bool) *Worker {
	r.mu.Lock()
	defer r.mu.Unlock()
	var best *Worker
	for _, w := range r.workers {
		if !w.healthy {
			continue
		}
		if exclude != nil && exclude[w.Name] {
			continue
		}
		if best == nil {
			best = w
			continue
		}
		wFree := w.hasFreeSlotLocked()
		bFree := best.hasFreeSlotLocked()
		if wFree != bFree {
			if wFree {
				best = w
			}
			continue
		}
		if !wFree {
			wQueued := w.queuedLocked()
			bQueued := best.queuedLocked()
			if wQueued != bQueued {
				if wQueued < bQueued {
					best = w
				}
				continue
			}
		}
		wLoad := w.loadLocked()
		bLoad := best.loadLocked()
		if wLoad != bLoad {
			if wLoad < bLoad {
				best = w
			}
			continue
		}
		if w.Index < best.Index {
			best = w
		}
	}
	return best
}

func (r *Router) HealthyWorkers() []*Worker {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]*Worker, 0, len(r.workers))
	for _, w := range r.workers {
		if w.healthy {
			out = append(out, w)
		}
	}
	return out
}

type backendHealthResponse struct {
	Status       string          `json:"status"`
	Model        string          `json:"model"`
	Running      json.RawMessage `json:"running"`
	RunningSlots int             `json:"running_slots"`
	MaxBatch     int             `json:"max_batch"`
	Waiting      int             `json:"waiting"`
	MaxQueue     int             `json:"max_queue"`
}

func parseFlexibleRunning(raw json.RawMessage) bool {
	if len(raw) == 0 {
		return false
	}
	var b bool
	if err := json.Unmarshal(raw, &b); err == nil {
		return b
	}
	var n int
	if err := json.Unmarshal(raw, &n); err == nil {
		return n > 0
	}
	return false
}

// ProbeAll concurrently queries /health on every configured backend.
func (r *Router) ProbeAll(ctx context.Context) {
	var wg sync.WaitGroup
	for _, w := range r.workers {
		wg.Add(1)
		go func(worker *Worker) {
			defer wg.Done()
			r.probeWorker(ctx, worker)
		}(w)
	}
	wg.Wait()
}

func drainAndClose(body io.ReadCloser) {
	if body == nil {
		return
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(body, 64*1024))
	_ = body.Close()
}

func (r *Router) probeWorker(ctx context.Context, w *Worker) {
	if r.stopCtx.Err() != nil {
		return
	}
	r.mu.Lock()
	snapSeq := w.stateSeq
	r.mu.Unlock()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, w.BaseURL+"/health", nil)
	if err != nil {
		r.recordHealthFailure(w, err.Error())
		return
	}
	resp, err := r.healthClient.Do(req)
	if err != nil {
		if r.stopCtx.Err() != nil {
			return
		}
		if isDialConnectError(err) {
			r.MarkUnhealthy(w, err.Error())
			return
		}
		r.recordHealthFailure(w, err.Error())
		return
	}
	defer drainAndClose(resp.Body)

	if resp.StatusCode != http.StatusOK {
		if r.stopCtx.Err() != nil {
			return
		}
		r.recordHealthFailure(w, fmt.Sprintf("health status %d", resp.StatusCode))
		return
	}

	var hr backendHealthResponse
	if err := json.NewDecoder(resp.Body).Decode(&hr); err != nil {
		if r.stopCtx.Err() != nil {
			return
		}
		r.recordHealthFailure(w, fmt.Sprintf("invalid health json: %v", err))
		return
	}
	if hr.Status != "" && hr.Status != "ok" {
		if r.stopCtx.Err() != nil {
			return
		}
		r.recordHealthFailure(w, fmt.Sprintf("health status=%s", hr.Status))
		return
	}

	running := parseFlexibleRunning(hr.Running)
	runningSlots := hr.RunningSlots
	if runningSlots <= 0 && running {
		runningSlots = 1
	}
	if runningSlots > 0 {
		running = true
	}
	maxBatch := hr.MaxBatch
	if maxBatch <= 0 {
		maxBatch = 1
	}

	r.mu.Lock()
	wasHealthy := w.healthy
	w.healthy = true
	w.healthFailures = 0
	w.lastHealthErr = ""
	if hr.Model != "" {
		w.remoteModel = hr.Model
	}
	if !wasHealthy {
		// Worker recovered from unhealthy -> healthy; assume VRAM and in-memory
		// ResponseStore were lost on restart, demote VRAM slots to ssdParked and purge respOwners.
		r.demoteAllVRAMSlotsLocked(w, time.Now())
		r.respOwners.DeleteByWorker(w.Name)
	}
	w.remoteMaxQueue = hr.MaxQueue
	w.remoteMaxBatch = maxBatch
	if len(w.vramSlots) > w.effectiveMaxBatchLocked() {
		if r.evictExcessVRAMSlotsLocked(w, time.Now()) {
			r.triggerAsyncSaveLocked()
		}
	}
	// Only apply remote load snapshot if no local Select/Release/MarkQueueFull occurred during the probe.
	if w.stateSeq == snapSeq {
		w.remoteRunning = running
		w.remoteRunningSlots = runningSlots
		w.remoteWaiting = hr.Waiting
	}
	r.mu.Unlock()
}

type WorkerHealthView struct {
	Name              string `json:"name"`
	URL               string `json:"url"`
	Healthy           bool   `json:"healthy"`
	Model             string `json:"model,omitempty"`
	Running           bool   `json:"running"`
	RunningSlots      int    `json:"running_slots"`
	MaxBatch          int    `json:"max_batch"`
	Waiting           int    `json:"waiting"`
	MaxQueue          int    `json:"max_queue"`
	InFlight          int    `json:"in_flight"`
	VRAMHotSlots      int    `json:"vram_hot_slots"`
	VRAMHotPrefixes   int    `json:"vram_hot_prefixes"`
	SSDParkedPrefixes int    `json:"ssd_parked_prefixes"`
	LastError         string `json:"last_error,omitempty"`
}

type AggregatedHealth struct {
	Status         string             `json:"status"`
	Model          string             `json:"model"`
	Running        bool               `json:"running"`
	Waiting        int                `json:"waiting"`
	MaxQueue       int                `json:"max_queue"`
	HealthyWorkers int                `json:"healthy_workers"`
	TotalWorkers   int                `json:"total_workers"`
	Workers        []WorkerHealthView `json:"workers"`
}

func (r *Router) HealthSnapshot() AggregatedHealth {
	r.mu.Lock()
	defer r.mu.Unlock()

	out := AggregatedHealth{
		Status:       "unhealthy",
		TotalWorkers: len(r.workers),
		Workers:      make([]WorkerHealthView, len(r.workers)),
	}

	for i, w := range r.workers {
		running := false
		runningSlots := 0
		waiting := 0
		maxBatch := w.effectiveMaxBatchLocked()
		if w.healthy {
			running = w.remoteRunning || w.remoteRunningSlots > 0 || w.inFlight > 0
			runningSlots = w.remoteRunningSlots
			if runningSlots <= 0 && w.remoteRunning {
				runningSlots = 1
			}
			inFlightRunning := w.inFlight
			if inFlightRunning > maxBatch {
				inFlightRunning = maxBatch
			}
			if inFlightRunning > runningSlots {
				runningSlots = inFlightRunning
			}
			waiting = w.remoteWaiting
		}
		out.Workers[i] = WorkerHealthView{
			Name:              w.Name,
			URL:               w.BaseURL,
			Healthy:           w.healthy,
			Model:             w.remoteModel,
			Running:           running,
			RunningSlots:      runningSlots,
			MaxBatch:          maxBatch,
			Waiting:           waiting,
			MaxQueue:          w.remoteMaxQueue,
			InFlight:          w.inFlight,
			VRAMHotSlots:      len(w.vramSlots),
			VRAMHotPrefixes:   w.vramHotPrefixCountLocked(),
			SSDParkedPrefixes: w.ssdParked.Len(),
			LastError:         w.lastHealthErr,
		}
		if w.healthy {
			out.HealthyWorkers++
			if out.Model == "" && w.remoteModel != "" {
				out.Model = w.remoteModel
			}
			if running {
				out.Running = true
			}
			out.Waiting += waiting
			out.MaxQueue += w.remoteMaxQueue
		}
	}
	if out.HealthyWorkers > 0 {
		out.Status = "ok"
	}
	return out
}

type RouterTelemetry struct {
	UptimeS           float64                         `json:"uptime_s"`
	HealthyWorkers    int                             `json:"healthy_workers"`
	TotalWorkers      int                             `json:"total_workers"`
	TotalRequests     uint64                          `json:"total_requests"`
	Routes            map[RouteReason]uint64          `json:"routes"`
	VRAMHitRate       float64                         `json:"vram_hit_rate"`
	SSDHitRate        float64                         `json:"ssd_hit_rate"`
	PrefixHitRate     float64                         `json:"prefix_hit_rate"`
	PromptTokensTotal uint64                          `json:"prompt_tokens_total"`
	CachedTokensTotal uint64                          `json:"cached_tokens_total"`
	CompletionTokens  uint64                          `json:"completion_tokens_total"`
	TokenCacheHitRate float64                         `json:"token_cache_hit_rate"`
	SSDRestoresTotal  uint64                          `json:"ssd_restores_total"`
	SSDRestoresActive int64                           `json:"ssd_restores_active"`
	ClientCancels     uint64                          `json:"client_cancels"`
	ActiveSessions    int                             `json:"active_sessions"`
	ResponseOwners    int                             `json:"response_owners"`
	Workers           map[string]WorkerTelemetryEntry `json:"workers"`
}

type WorkerTelemetryEntry struct {
	Healthy           bool `json:"healthy"`
	InFlight          int  `json:"in_flight"`
	RemoteRunning     bool `json:"remote_running"`
	RunningSlots      int  `json:"running_slots"`
	MaxBatch          int  `json:"max_batch"`
	RemoteWaiting     int  `json:"remote_waiting"`
	VRAMHotSlots      int  `json:"vram_hot_slots"`
	VRAMHotPrefixes   int  `json:"vram_hot_prefixes"`
	SSDParkedPrefixes int  `json:"ssd_parked_prefixes"`
}

func (r *Router) TelemetrySnapshot() RouterTelemetry {
	r.mu.Lock()
	defer r.mu.Unlock()

	routes := map[RouteReason]uint64{
		RouteVRAMHot:       r.routeCounts[RouteVRAMHot],
		RouteVRAMHotWait:   r.routeCounts[RouteVRAMHotWait],
		RouteSSDParked:     r.routeCounts[RouteSSDParked],
		RouteSSDParkedWait: r.routeCounts[RouteSSDParkedWait],
		RouteSpillShort:    r.routeCounts[RouteSpillShort],
		RouteSpillBusy:     r.routeCounts[RouteSpillBusy],
		RouteIdleLRU:       r.routeCounts[RouteIdleLRU],
		RouteLeastLoaded:   r.routeCounts[RouteLeastLoaded],
		RouteFailover:      r.routeCounts[RouteFailover],
		RouteRespPin:       r.routeCounts[RouteRespPin],
	}

	vramHits := routes[RouteVRAMHot] + routes[RouteVRAMHotWait]
	ssdHits := routes[RouteSSDParked] + routes[RouteSSDParkedWait]

	var vramRate, ssdRate, prefixRate, tokCacheRate float64
	if r.totalRequests > 0 {
		total := float64(r.totalRequests)
		vramRate = float64(vramHits) / total
		ssdRate = float64(ssdHits) / total
		prefixRate = float64(vramHits+ssdHits+routes[RouteRespPin]) / total
	}
	if r.promptTokensTotal > 0 {
		tokCacheRate = float64(r.cachedTokensTotal) / float64(r.promptTokensTotal)
	}

	healthyCount := 0
	activeSessions := 0
	workerViews := make(map[string]WorkerTelemetryEntry, len(r.workers))
	for _, w := range r.workers {
		if w.healthy {
			healthyCount++
		}
		activeSessions += len(w.vramSlots)
		runningSlots := w.remoteRunningSlots
		if runningSlots <= 0 && w.remoteRunning {
			runningSlots = 1
		}
		workerViews[w.Name] = WorkerTelemetryEntry{
			Healthy:           w.healthy,
			InFlight:          w.inFlight,
			RemoteRunning:     w.remoteRunning,
			RunningSlots:      runningSlots,
			MaxBatch:          w.effectiveMaxBatchLocked(),
			RemoteWaiting:     w.remoteWaiting,
			VRAMHotSlots:      len(w.vramSlots),
			VRAMHotPrefixes:   w.vramHotPrefixCountLocked(),
			SSDParkedPrefixes: w.ssdParked.Len(),
		}
	}

	return RouterTelemetry{
		UptimeS:           time.Since(r.startedAt).Seconds(),
		HealthyWorkers:    healthyCount,
		TotalWorkers:      len(r.workers),
		TotalRequests:     r.totalRequests,
		Routes:            routes,
		VRAMHitRate:       vramRate,
		SSDHitRate:        ssdRate,
		PrefixHitRate:     prefixRate,
		PromptTokensTotal: r.promptTokensTotal,
		CachedTokensTotal: r.cachedTokensTotal,
		CompletionTokens:  r.completionTokensTotal,
		TokenCacheHitRate: tokCacheRate,
		SSDRestoresTotal:  r.ssdRestoresTotal,
		SSDRestoresActive: r.ssdRestoresActive.Load(),
		ClientCancels:     r.clientCancels,
		ActiveSessions:    activeSessions,
		ResponseOwners:    r.respOwners.Len(),
		Workers:           workerViews,
	}
}
