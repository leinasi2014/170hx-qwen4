package main

import (
	"container/list"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"time"
)

const (
	stateFileVersion      = 1
	minParkDemoteTokens   = 1024
	stateSaveDebounceWait = 2 * time.Second
	stateSaveMaxAgeWait   = 15 * time.Second
	maxDemoteRecentTail   = 8
	maxDemoteMidSample    = 8
	maxDemoteTotalPerSess = 1 + maxDemoteRecentTail + maxDemoteMidSample
)

type RouteReason string

const (
	RouteVRAMHot       RouteReason = "vram_hot"
	RouteVRAMHotWait   RouteReason = "vram_hot_wait"
	RouteSSDParked     RouteReason = "ssd_parked"
	RouteSSDParkedWait RouteReason = "ssd_parked_wait"
	RouteSpillShort    RouteReason = "spill_short"
	RouteSpillBusy     RouteReason = "spill_busy"
	RouteIdleLRU       RouteReason = "idle_lru"
	RouteLeastLoaded   RouteReason = "least_loaded"
	RouteFailover      RouteReason = "failover"
	RouteRespPin       RouteReason = "resp_pin"
)

type ParkedEntry struct {
	Hash      string
	EstTokens int
	LastUsed  time.Time
}

// ParkedLRU is an O(1) bounded LRU cache for SSD-parked prefix hashes.
// Callers must hold the router mutex.
type ParkedLRU struct {
	cap   int
	ll    *list.List
	items map[string]*list.Element
}

func NewParkedLRU(capacity int) *ParkedLRU {
	if capacity <= 0 {
		capacity = 2048
	}
	return &ParkedLRU{
		cap:   capacity,
		ll:    list.New(),
		items: make(map[string]*list.Element),
	}
}

func (c *ParkedLRU) Len() int {
	return len(c.items)
}

func (c *ParkedLRU) Peek(hash string) (ParkedEntry, bool) {
	el, ok := c.items[hash]
	if !ok {
		return ParkedEntry{}, false
	}
	return el.Value.(ParkedEntry), true
}

func (c *ParkedLRU) Put(hash string, estTokens int, lastUsed time.Time) {
	if el, ok := c.items[hash]; ok {
		entry := el.Value.(ParkedEntry)
		if estTokens > entry.EstTokens {
			entry.EstTokens = estTokens
		}
		if lastUsed.After(entry.LastUsed) {
			entry.LastUsed = lastUsed
		}
		el.Value = entry
		c.ll.MoveToFront(el)
		return
	}
	el := c.ll.PushFront(ParkedEntry{
		Hash:      hash,
		EstTokens: estTokens,
		LastUsed:  lastUsed,
	})
	c.items[hash] = el
	for c.ll.Len() > c.cap {
		tail := c.ll.Back()
		if tail == nil {
			break
		}
		evicted := tail.Value.(ParkedEntry)
		delete(c.items, evicted.Hash)
		c.ll.Remove(tail)
	}
}

func (c *ParkedLRU) Delete(hash string) {
	if el, ok := c.items[hash]; ok {
		delete(c.items, hash)
		c.ll.Remove(el)
	}
}

// Snapshot returns entries ordered from MRU to LRU.
func (c *ParkedLRU) Snapshot() []ParkedEntry {
	out := make([]ParkedEntry, 0, c.ll.Len())
	for el := c.ll.Front(); el != nil; el = el.Next() {
		out = append(out, el.Value.(ParkedEntry))
	}
	return out
}

type RespOwnerEntry struct {
	RespID     string
	WorkerName string
	RootHash   string
	EstTokens  int
	UpdatedAt  time.Time
}

// RespOwnerLRU is an O(1) bounded LRU cache mapping OpenAI Responses IDs
// ("resp_...") to their owning backend worker and session root hash.
// Callers must hold the router mutex.
type RespOwnerLRU struct {
	cap   int
	ll    *list.List
	items map[string]*list.Element
}

func NewRespOwnerLRU(capacity int) *RespOwnerLRU {
	if capacity <= 0 {
		capacity = 2048
	}
	return &RespOwnerLRU{
		cap:   capacity,
		ll:    list.New(),
		items: make(map[string]*list.Element),
	}
}

func (c *RespOwnerLRU) Len() int {
	return len(c.items)
}

func (c *RespOwnerLRU) Peek(respID string) (RespOwnerEntry, bool) {
	el, ok := c.items[respID]
	if !ok {
		return RespOwnerEntry{}, false
	}
	return el.Value.(RespOwnerEntry), true
}

func (c *RespOwnerLRU) Get(respID string) (RespOwnerEntry, bool) {
	el, ok := c.items[respID]
	if !ok {
		return RespOwnerEntry{}, false
	}
	c.ll.MoveToFront(el)
	return el.Value.(RespOwnerEntry), true
}

func (c *RespOwnerLRU) Put(entry RespOwnerEntry) {
	if entry.RespID == "" || entry.WorkerName == "" {
		return
	}
	if el, ok := c.items[entry.RespID]; ok {
		prev := el.Value.(RespOwnerEntry)
		if entry.RootHash == "" {
			entry.RootHash = prev.RootHash
		}
		if entry.EstTokens < prev.EstTokens {
			entry.EstTokens = prev.EstTokens
		}
		if entry.UpdatedAt.IsZero() {
			entry.UpdatedAt = prev.UpdatedAt
		}
		el.Value = entry
		c.ll.MoveToFront(el)
		return
	}
	el := c.ll.PushFront(entry)
	c.items[entry.RespID] = el
	for c.ll.Len() > c.cap {
		tail := c.ll.Back()
		if tail == nil {
			break
		}
		evicted := tail.Value.(RespOwnerEntry)
		delete(c.items, evicted.RespID)
		c.ll.Remove(tail)
	}
}

func (c *RespOwnerLRU) Delete(respID string) {
	if el, ok := c.items[respID]; ok {
		delete(c.items, respID)
		c.ll.Remove(el)
	}
}

func (c *RespOwnerLRU) DeleteByWorker(workerName string) int {
	removed := 0
	for el := c.ll.Front(); el != nil; {
		next := el.Next()
		entry := el.Value.(RespOwnerEntry)
		if entry.WorkerName == workerName {
			delete(c.items, entry.RespID)
			c.ll.Remove(el)
			removed++
		}
		el = next
	}
	return removed
}

type vramSlot struct {
	rootHash    string
	leafHash    string
	prefixes    map[string]int
	lastUsedSeq uint64
	persisted   bool
}

type Worker struct {
	Index   int
	Name    string
	BaseURL string
	HostKey string

	// Protected by Router.mu:
	healthy            bool
	healthFailures     int
	remoteModel        string
	remoteRunning      bool
	remoteRunningSlots int
	remoteMaxBatch     int
	remoteWaiting      int
	remoteMaxQueue     int
	inFlight           int
	stateSeq           uint64
	lastActiveAt       time.Time
	lastActiveSeq      uint64
	lastHealthErr      string

	vramSlots        []vramSlot
	inflightPrefixes map[string]int
	ssdParked        *ParkedLRU
}

func (w *Worker) effectiveMaxBatchLocked() int {
	if w.remoteMaxBatch > 1 {
		return w.remoteMaxBatch
	}
	return 1
}

// loadLocked computes total effective load without double-counting router inFlight
// and /health-reported remote running_slots/waiting state.
func (w *Worker) loadLocked() int {
	remoteRunning := w.remoteRunningSlots
	if remoteRunning <= 0 && w.remoteRunning {
		remoteRunning = 1
	}
	remoteLoad := w.remoteWaiting + remoteRunning
	if w.inFlight > remoteLoad {
		return w.inFlight
	}
	return remoteLoad
}

func (w *Worker) isIdleLocked() bool {
	return w.loadLocked() == 0
}

func (w *Worker) hasFreeSlotLocked() bool {
	return w.loadLocked() < w.effectiveMaxBatchLocked()
}

func (w *Worker) queuedLocked() int {
	q := w.loadLocked() - w.effectiveMaxBatchLocked()
	if q < 0 {
		return 0
	}
	return q
}

func (w *Worker) vramHotContainsLocked(hash string) bool {
	for i := range w.vramSlots {
		if _, ok := w.vramSlots[i].prefixes[hash]; ok {
			return true
		}
	}
	return false
}

// matchVRAMSlotLocked finds an existing vramSlot on w whose lineage matches fp.
// A slot matches when slot.leafHash appears in fp.Prefixes (fp extends or repeats
// that slot's branch, preferring the deepest prefix match then MRU), or when
// fp.DeepestHash() is already in slot.prefixes (fp re-queries an ancestor prefix
// on that branch, preferring MRU). Returns (-1, false) when fp diverges onto a
// new branch/fork and must occupy its own VRAM slot.
func (w *Worker) matchVRAMSlotLocked(fp Fingerprint) (int, bool) {
	if len(w.vramSlots) == 0 || len(fp.Prefixes) == 0 {
		return -1, false
	}

	bestExtIdx := -1
	bestExtDepth := -1
	for i := range w.vramSlots {
		leaf := w.vramSlots[i].leafHash
		if leaf == "" {
			continue
		}
		for pi := len(fp.Prefixes) - 1; pi >= 0; pi-- {
			if fp.Prefixes[pi].Hash == leaf {
				if bestExtIdx < 0 ||
					pi > bestExtDepth ||
					(pi == bestExtDepth && w.vramSlots[i].lastUsedSeq > w.vramSlots[bestExtIdx].lastUsedSeq) {
					bestExtIdx = i
					bestExtDepth = pi
				}
				break
			}
		}
	}
	if bestExtIdx >= 0 {
		return bestExtIdx, true
	}

	deepest := fp.DeepestHash()
	bestSubIdx := -1
	for i := range w.vramSlots {
		if _, ok := w.vramSlots[i].prefixes[deepest]; ok {
			if bestSubIdx < 0 || w.vramSlots[i].lastUsedSeq > w.vramSlots[bestSubIdx].lastUsedSeq {
				bestSubIdx = i
			}
		}
	}
	return bestSubIdx, false
}

func (w *Worker) vramHotSlotByRootLocked(rootHash string) int {
	best := -1
	for i := range w.vramSlots {
		if w.vramSlots[i].rootHash == rootHash {
			if best < 0 || w.vramSlots[i].lastUsedSeq > w.vramSlots[best].lastUsedSeq {
				best = i
			}
		}
	}
	return best
}

func (w *Worker) vramHotPrefixCountLocked() int {
	n := 0
	for i := range w.vramSlots {
		n += len(w.vramSlots[i].prefixes)
	}
	return n
}

func (w *Worker) hasFreeVRAMSlotLocked() bool {
	return len(w.vramSlots) < w.effectiveMaxBatchLocked()
}

type demoteItem struct {
	hash string
	tok  int
}

// selectDemoteCheckpoints compacts a live session's prefix map into at most
// maxDemoteTotalPerSess (17) representative checkpoints: root + up to 8 evenly
// spaced mid-session checkpoints + last 8 longest prefixes, sorted ascending by
// EstTokens so inserting them in order keeps longest prefixes MRU.
// Returns nil if the session's max EstTokens < minParkDemoteTokens.
func selectDemoteCheckpoints(vramHot map[string]int, rootHash string) []demoteItem {
	if len(vramHot) == 0 {
		return nil
	}
	all := make([]demoteItem, 0, len(vramHot))
	maxTokens := 0
	for h, tok := range vramHot {
		if tok > maxTokens {
			maxTokens = tok
		}
		all = append(all, demoteItem{hash: h, tok: tok})
	}
	if maxTokens < minParkDemoteTokens {
		return nil
	}
	sort.Slice(all, func(i, j int) bool {
		if all[i].tok != all[j].tok {
			return all[i].tok < all[j].tok
		}
		return all[i].hash < all[j].hash
	})
	if len(all) <= maxDemoteTotalPerSess {
		return all
	}

	picked := make(map[string]demoteItem, maxDemoteTotalPerSess)
	// 1. Always preserve root hash (or shortest prefix if root not present).
	if tok, ok := vramHot[rootHash]; ok && rootHash != "" {
		picked[rootHash] = demoteItem{hash: rootHash, tok: tok}
	} else {
		picked[all[0].hash] = all[0]
	}

	// 2. Always preserve the last maxDemoteRecentTail longest turn prefixes.
	tailStart := len(all) - maxDemoteRecentTail
	if tailStart < 1 {
		tailStart = 1
	}
	for i := tailStart; i < len(all); i++ {
		picked[all[i].hash] = all[i]
	}

	// 3. Evenly subsample up to maxDemoteMidSample checkpoints across all[1:tailStart].
	midLen := tailStart - 1
	if midLen > 0 {
		if midLen <= maxDemoteMidSample {
			for i := 1; i < tailStart; i++ {
				picked[all[i].hash] = all[i]
			}
		} else {
			for k := 0; k < maxDemoteMidSample; k++ {
				idx := 1 + (k*(midLen-1))/(maxDemoteMidSample-1)
				picked[all[idx].hash] = all[idx]
			}
		}
	}

	out := make([]demoteItem, 0, len(picked))
	for _, item := range picked {
		out = append(out, item)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].tok != out[j].tok {
			return out[i].tok < out[j].tok
		}
		return out[i].hash < out[j].hash
	})
	return out
}

type persistedState struct {
	Version int                             `json:"version"`
	SavedAt time.Time                       `json:"saved_at"`
	Workers map[string]persistedWorkerState `json:"workers"`
}

type persistedWorkerState struct {
	SSDParked []persistedParkedEntry `json:"ssd_parked"`
}

type persistedParkedEntry struct {
	Hash           string `json:"hash"`
	EstTokens      int    `json:"est_tokens"`
	LastUsedUnixNS int64  `json:"last_used_unix_ns"`
}

func (r *Router) loadStateFile() error {
	if r.cfg.StateFile == "" {
		return nil
	}
	raw, err := os.ReadFile(r.cfg.StateFile)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return fmt.Errorf("read state file %q: %w", r.cfg.StateFile, err)
	}
	if len(raw) == 0 {
		return nil
	}
	var st persistedState
	if err := json.Unmarshal(raw, &st); err != nil {
		return fmt.Errorf("parse state file %q: %w", r.cfg.StateFile, err)
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	for _, w := range r.workers {
		ws, ok := st.Workers[w.Name]
		if !ok {
			continue
		}
		// Insert from oldest (tail) to newest (head) so MRU order is preserved.
		for i := len(ws.SSDParked) - 1; i >= 0; i-- {
			e := ws.SSDParked[i]
			if e.Hash == "" {
				continue
			}
			ts := time.Unix(0, e.LastUsedUnixNS)
			w.ssdParked.Put(e.Hash, e.EstTokens, ts)
		}
	}
	return nil
}

// snapshotPersistedState captures ssdParked plus compacted checkpoints of live
// vramSlots sessions so a clean router restart preserves active affinity.
func (r *Router) snapshotPersistedState() persistedState {
	r.mu.Lock()
	defer r.mu.Unlock()
	now := time.Now().UTC()
	st := persistedState{
		Version: stateFileVersion,
		SavedAt: now,
		Workers: make(map[string]persistedWorkerState, len(r.workers)),
	}
	for _, w := range r.workers {
		vramTS := w.lastActiveAt
		if vramTS.IsZero() {
			vramTS = now
		}
		vramTSNano := vramTS.UnixNano()

		// Order active vramSlots from most-recently-used to oldest without mutating w.vramSlots.
		var orderedSlots []vramSlot
		if len(w.vramSlots) > 0 {
			orderedSlots = make([]vramSlot, len(w.vramSlots))
			copy(orderedSlots, w.vramSlots)
			if len(orderedSlots) > 1 {
				sort.Slice(orderedSlots, func(i, j int) bool {
					return orderedSlots[i].lastUsedSeq > orderedSlots[j].lastUsedSeq
				})
			}
		}

		estCap := len(orderedSlots)*maxDemoteTotalPerSess + w.ssdParked.Len()
		if estCap > w.ssdParked.cap {
			estCap = w.ssdParked.cap
		}
		seen := make(map[string]struct{}, estCap)
		persisted := make([]persistedParkedEntry, 0, estCap)

		for si := range orderedSlots {
			vramCkpts := selectDemoteCheckpoints(orderedSlots[si].prefixes, orderedSlots[si].rootHash)
			for i := len(vramCkpts) - 1; i >= 0; i-- {
				item := vramCkpts[i]
				if _, dup := seen[item.hash]; dup {
					continue
				}
				seen[item.hash] = struct{}{}
				persisted = append(persisted, persistedParkedEntry{
					Hash:           item.hash,
					EstTokens:      item.tok,
					LastUsedUnixNS: vramTSNano,
				})
				if len(persisted) >= w.ssdParked.cap {
					break
				}
			}
			if len(persisted) >= w.ssdParked.cap {
				break
			}
		}

		if len(persisted) < w.ssdParked.cap {
			for el := w.ssdParked.ll.Front(); el != nil; el = el.Next() {
				e := el.Value.(ParkedEntry)
				if _, dup := seen[e.Hash]; dup {
					continue
				}
				seen[e.Hash] = struct{}{}
				persisted = append(persisted, persistedParkedEntry{
					Hash:           e.Hash,
					EstTokens:      e.EstTokens,
					LastUsedUnixNS: e.LastUsed.UnixNano(),
				})
				if len(persisted) >= w.ssdParked.cap {
					break
				}
			}
		}

		st.Workers[w.Name] = persistedWorkerState{
			SSDParked: persisted,
		}
	}
	return st
}

// SaveState writes the persisted affinity table atomically via temp file + fsync + rename.
func (r *Router) SaveState() error {
	if r.cfg.StateFile == "" {
		return nil
	}
	r.saveMu.Lock()
	defer r.saveMu.Unlock()

	st := r.snapshotPersistedState()
	data, err := json.Marshal(st)
	if err != nil {
		return fmt.Errorf("marshal state: %w", err)
	}

	dir := filepath.Dir(r.cfg.StateFile)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("create state dir %q: %w", dir, err)
	}
	tmp, err := os.CreateTemp(dir, ".seppia-affinity-*.tmp")
	if err != nil {
		return fmt.Errorf("create temp state file: %w", err)
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()

	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("write temp state file: %w", err)
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("sync temp state file: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("close temp state file: %w", err)
	}
	if err := os.Rename(tmpPath, r.cfg.StateFile); err != nil {
		return fmt.Errorf("rename state file: %w", err)
	}
	cleanup = false
	return nil
}

func (r *Router) triggerAsyncSaveLocked() {
	if r.cfg.StateFile == "" || r.saveCh == nil {
		return
	}
	r.saveTriggers++
	select {
	case r.saveCh <- struct{}{}:
	default:
	}
}

func (r *Router) stateSaverLoop() {
	defer r.saveWg.Done()
	var (
		debounceTimer *time.Timer
		debounceC     <-chan time.Time
		maxAgeTimer   *time.Timer
		maxAgeC       <-chan time.Time
		dirty         bool
	)

	stopTimer := func(t *time.Timer) {
		if t == nil {
			return
		}
		if !t.Stop() {
			select {
			case <-t.C:
			default:
			}
		}
	}

	flush := func() {
		stopTimer(debounceTimer)
		debounceC = nil
		stopTimer(maxAgeTimer)
		maxAgeC = nil
		if !dirty {
			return
		}
		dirty = false
		if err := r.SaveState(); err != nil {
			r.logf("warn: async state save failed: %v", err)
		}
	}

	for {
		select {
		case <-r.saveCh:
			if !dirty {
				dirty = true
				if maxAgeTimer == nil {
					maxAgeTimer = time.NewTimer(stateSaveMaxAgeWait)
				} else {
					stopTimer(maxAgeTimer)
					maxAgeTimer.Reset(stateSaveMaxAgeWait)
				}
				maxAgeC = maxAgeTimer.C
			}
			if debounceTimer == nil {
				debounceTimer = time.NewTimer(stateSaveDebounceWait)
			} else {
				stopTimer(debounceTimer)
				debounceTimer.Reset(stateSaveDebounceWait)
			}
			debounceC = debounceTimer.C
		case <-debounceC:
			flush()
		case <-maxAgeC:
			flush()
		case <-r.stopCh:
			// Close() performs the single synchronous final SaveState() after saveWg.Wait().
			stopTimer(debounceTimer)
			stopTimer(maxAgeTimer)
			return
		}
	}
}
