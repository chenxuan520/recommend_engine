package feedback

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"recommend_engine/internal/catalog"
)

const (
	ActionLike          = "like"
	ActionPlayComplete  = "play_complete"
	ActionSkip          = "skip"
	ActionDislike       = "dislike"
	ActionDislikeArtist = "dislike_artist"

	skipExpirySeconds int64 = 7 * 24 * 3600
)

// Event represents a persisted user interaction signal.
type Event struct {
	UserID    string `json:"user_id"`
	SongName  string `json:"song_name,omitempty"`
	Artist    string `json:"artist,omitempty"`
	Action    string `json:"action"`
	Timestamp int64  `json:"timestamp"`
}

// UserState is the materialized preference & negative feedback state for a single user.
type UserState struct {
	UserID          string   `json:"user_id"`
	LikedSongs      []string `json:"liked_songs"`
	RecentPlays     []string `json:"recent_plays"`
	DislikedSongs   []string `json:"disliked_songs"`
	SkippedSongs    []string `json:"skipped_songs"`
	DislikedArtists []string `json:"disliked_artists"`
	EventCount      int      `json:"event_count"`
}

// Store defines the persistence contract for real-time user feedback events.
type Store interface {
	Record(ev Event) error
	GetUserState(userID string) UserState
	ClearUser(userID string) error
}

// FileStore is a thread-safe JSONL-backed feedback Store.
type FileStore struct {
	filePath string
	mu       sync.RWMutex
	events   []Event
}

// NewFileStore initializes a FileStore from filePath, creating parent directories and file if absent.
func NewFileStore(filePath string) (*FileStore, error) {
	dir := filepath.Dir(filePath)
	if err := os.MkdirAll(dir, 0755); err != nil {
		return nil, fmt.Errorf("create feedback directory: %w", err)
	}
	fs := &FileStore{
		filePath: filePath,
		events:   make([]Event, 0),
	}
	if err := fs.load(); err != nil {
		return nil, err
	}
	return fs, nil
}

func (s *FileStore) load() error {
	s.mu.Lock()
	defer s.mu.Unlock()

	f, err := os.OpenFile(s.filePath, os.O_RDONLY|os.O_CREATE, 0644)
	if err != nil {
		return fmt.Errorf("open feedback file: %w", err)
	}
	defer f.Close()

	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		line := scanner.Bytes()
		if len(line) == 0 {
			continue
		}
		var ev Event
		if err := json.Unmarshal(line, &ev); err != nil {
			continue
		}
		s.events = append(s.events, ev)
	}
	return scanner.Err()
}

// IsValidAction reports whether action is a supported feedback type.
func IsValidAction(action string) bool {
	switch action {
	case ActionLike, ActionPlayComplete, ActionSkip, ActionDislike, ActionDislikeArtist:
		return true
	default:
		return false
	}
}

// Record appends a feedback event to both disk and in-memory state.
func (s *FileStore) Record(ev Event) error {
	ev.Action = strings.TrimSpace(strings.ToLower(ev.Action))
	if !IsValidAction(ev.Action) {
		return fmt.Errorf("unsupported feedback action: %q", ev.Action)
	}
	if ev.Timestamp == 0 {
		ev.Timestamp = time.Now().Unix()
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	dir := filepath.Dir(s.filePath)
	if err := os.MkdirAll(dir, 0755); err != nil {
		return fmt.Errorf("create feedback directory: %w", err)
	}
	f, err := os.OpenFile(s.filePath, os.O_APPEND|os.O_WRONLY|os.O_CREATE, 0644)
	if err != nil {
		return fmt.Errorf("open feedback file for append: %w", err)
	}
	defer f.Close()

	if err := json.NewEncoder(f).Encode(ev); err != nil {
		return fmt.Errorf("write feedback event: %w", err)
	}
	s.events = append(s.events, ev)
	return nil
}

func formatSongQuery(songName, artist string) string {
	sn := strings.TrimSpace(songName)
	ar := strings.TrimSpace(artist)
	if sn != "" && ar != "" && !strings.Contains(sn, " - ") {
		return sn + " - " + ar
	}
	return sn
}

func songKey(songName string) string {
	if pos := strings.LastIndex(songName, " - "); pos > 0 {
		titlePart := catalog.StripBaseTitle(catalog.NormalizeTitle(songName[:pos]))
		if titlePart == "" {
			return ""
		}
		artPart := catalog.ExtractPrimaryArtist(songName[pos+3:])
		if artPart != "" {
			return titlePart + "\x00" + artPart
		}
		return titlePart
	}
	return catalog.StripBaseTitle(catalog.NormalizeTitle(songName))
}

// GetUserState aggregates the effective likes, recent plays, skips, dislikes, and blocked artists for userID.
func (s *FileStore) GetUserState(userID string) UserState {
	s.mu.RLock()
	defer s.mu.RUnlock()

	type songStatus struct {
		query  string
		action string
		seq    int
		ts     int64
	}
	latestBySong := make(map[string]songStatus)
	dislikedArtists := make(map[string]struct{})
	artistList := make([]string, 0)
	count := 0
	seqCounter := 0

	for _, ev := range s.events {
		if ev.UserID != userID {
			continue
		}
		count++
		if ev.Action == ActionDislikeArtist {
			for _, art := range catalog.SplitArtists(ev.Artist) {
				if art == "" {
					continue
				}
				if _, ok := dislikedArtists[art]; !ok {
					dislikedArtists[art] = struct{}{}
					artistList = append(artistList, art)
				}
			}
			continue
		}
		q := formatSongQuery(ev.SongName, ev.Artist)
		k := songKey(q)
		if k == "" {
			continue
		}
		seqCounter++
		latestBySong[k] = songStatus{
			query:  q,
			action: ev.Action,
			seq:    seqCounter,
			ts:     ev.Timestamp,
		}
	}

	keys := make([]string, 0, len(latestBySong))
	for k := range latestBySong {
		keys = append(keys, k)
	}
	// Preserve most-recent interaction order descending
	sort.Slice(keys, func(i, j int) bool {
		return latestBySong[keys[i]].seq > latestBySong[keys[j]].seq
	})

	now := time.Now().Unix()
	state := UserState{
		UserID:          userID,
		DislikedArtists: artistList,
		EventCount:      count,
	}
	for _, k := range keys {
		st := latestBySong[k]
		switch st.action {
		case ActionLike:
			state.LikedSongs = append(state.LikedSongs, st.query)
		case ActionPlayComplete:
			state.RecentPlays = append(state.RecentPlays, st.query)
		case ActionDislike:
			state.DislikedSongs = append(state.DislikedSongs, st.query)
		case ActionSkip:
			if st.ts == 0 || (now-st.ts) <= skipExpirySeconds {
				state.SkippedSongs = append(state.SkippedSongs, st.query)
			}
		}
	}
	return state
}

// ClearUser removes all persisted feedback events belonging to userID.
func (s *FileStore) ClearUser(userID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	kept := make([]Event, 0, len(s.events))
	changed := false
	for _, ev := range s.events {
		if ev.UserID == userID {
			changed = true
			continue
		}
		kept = append(kept, ev)
	}
	if !changed {
		return nil
	}

	dir := filepath.Dir(s.filePath)
	if err := os.MkdirAll(dir, 0755); err != nil {
		return fmt.Errorf("create feedback directory: %w", err)
	}
	tmp, err := os.CreateTemp(dir, ".feedback-*.tmp")
	if err != nil {
		return fmt.Errorf("create temp feedback file: %w", err)
	}
	tmpName := tmp.Name()
	cleanupTmp := func() {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
	}

	enc := json.NewEncoder(tmp)
	for _, ev := range kept {
		if err := enc.Encode(ev); err != nil {
			cleanupTmp()
			return fmt.Errorf("rewrite feedback file: %w", err)
		}
	}
	if err := tmp.Sync(); err != nil {
		cleanupTmp()
		return fmt.Errorf("sync temp feedback file: %w", err)
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return fmt.Errorf("close temp feedback file: %w", err)
	}
	if err := os.Chmod(tmpName, 0644); err != nil {
		_ = os.Remove(tmpName)
		return fmt.Errorf("chmod temp feedback file: %w", err)
	}
	if err := os.Rename(tmpName, s.filePath); err != nil {
		_ = os.Remove(tmpName)
		return fmt.Errorf("replace feedback file: %w", err)
	}
	s.events = kept
	return nil
}
