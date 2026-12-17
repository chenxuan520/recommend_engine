package feedback

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestFeedbackStoreLifecycleAndSuperseding(t *testing.T) {
	path := filepath.Join(t.TempDir(), "feedback.jsonl")
	st, err := NewFileStore(path)
	if err != nil {
		t.Fatal(err)
	}

	events := []Event{
		{UserID: "u1", SongName: "七里香", Artist: "周杰伦", Action: ActionDislike},
		{UserID: "u1", SongName: "晴天", Artist: "周杰伦", Action: ActionPlayComplete},
		{UserID: "u1", SongName: "七里香", Artist: "周杰伦", Action: ActionLike}, // supersedes prior dislike
		{UserID: "u1", SongName: "某首冷门歌", Artist: "BadArtist", Action: ActionSkip},
		{UserID: "u1", Artist: "BadArtist, Other", Action: ActionDislikeArtist},
		{UserID: "u2", SongName: "Someone Like You", Artist: "Adele", Action: ActionDislike},
	}
	for _, ev := range events {
		if err := st.Record(ev); err != nil {
			t.Fatal(err)
		}
	}

	// Reload from disk to verify persistence
	st2, err := NewFileStore(path)
	if err != nil {
		t.Fatal(err)
	}
	u1 := st2.GetUserState("u1")
	if u1.EventCount != 5 {
		t.Fatalf("expected 5 events for u1, got %d", u1.EventCount)
	}
	if len(u1.DislikedSongs) != 0 {
		t.Fatalf("expected like to supersede dislike on 七里香, got dislikes=%v", u1.DislikedSongs)
	}
	if len(u1.LikedSongs) != 1 || u1.LikedSongs[0] != "七里香 - 周杰伦" {
		t.Fatalf("unexpected liked songs: %v", u1.LikedSongs)
	}
	if len(u1.RecentPlays) != 1 || u1.RecentPlays[0] != "晴天 - 周杰伦" {
		t.Fatalf("unexpected recent plays: %v", u1.RecentPlays)
	}
	if len(u1.SkippedSongs) != 1 {
		t.Fatalf("unexpected skipped songs: %v", u1.SkippedSongs)
	}
	if len(u1.DislikedArtists) != 2 || u1.DislikedArtists[0] != "badartist" || u1.DislikedArtists[1] != "other" {
		t.Fatalf("unexpected disliked artists: %v", u1.DislikedArtists)
	}

	if err := st2.ClearUser("u1"); err != nil {
		t.Fatal(err)
	}
	if got := st2.GetUserState("u1").EventCount; got != 0 {
		t.Fatalf("expected u1 cleared, got %d events", got)
	}
	if got := st2.GetUserState("u2").EventCount; got != 1 {
		t.Fatalf("expected u2 preserved, got %d events", got)
	}
}

func TestFeedbackArtistSplitSameTitleNonCollisionAndSkipExpiry(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "feedback.jsonl")
	st, err := NewFileStore(path)
	if err != nil {
		t.Fatal(err)
	}

	now := time.Now().Unix()
	events := []Event{
		// Same song title by different artists must NOT collide
		{UserID: "u1", SongName: "朋友", Artist: "周华健", Action: ActionLike, Timestamp: now - 100},
		{UserID: "u1", SongName: "朋友", Artist: "谭咏麟", Action: ActionDislike, Timestamp: now - 90},
		{UserID: "u1", SongName: "晴天", Artist: "周杰伦", Action: ActionLike, Timestamp: now - 80},
		// Re-interacting with 朋友 - 周华健 moves it to first (most-recent)
		{UserID: "u1", SongName: "朋友", Artist: "周华健", Action: ActionLike, Timestamp: now - 10},
		// Multi-delimiter artist block
		{UserID: "u1", Artist: "歌手甲、歌手乙/歌手丙", Action: ActionDislikeArtist, Timestamp: now - 5},
		// Empty artist with song_name on dislike_artist must NOT block song title as artist
		{UserID: "u1", SongName: "误传歌名", Artist: "", Action: ActionDislikeArtist, Timestamp: now - 4},
		// Expired skip (8 days ago) vs fresh skip (1 hour ago)
		{UserID: "u1", SongName: "过期跳过曲", Artist: "X", Action: ActionSkip, Timestamp: now - 8*24*3600},
		{UserID: "u1", SongName: "近期跳过曲", Artist: "Y", Action: ActionSkip, Timestamp: now - 3600},
	}
	for _, ev := range events {
		if err := st.Record(ev); err != nil {
			t.Fatal(err)
		}
	}

	u1 := st.GetUserState("u1")
	if len(u1.LikedSongs) != 2 || u1.LikedSongs[0] != "朋友 - 周华健" || u1.LikedSongs[1] != "晴天 - 周杰伦" {
		t.Fatalf("expected latest-first liked songs without same-title collision, got %v", u1.LikedSongs)
	}
	if len(u1.DislikedSongs) != 1 || u1.DislikedSongs[0] != "朋友 - 谭咏麟" {
		t.Fatalf("expected disliked 朋友 - 谭咏麟 preserved, got %v", u1.DislikedSongs)
	}
	if len(u1.SkippedSongs) != 1 || u1.SkippedSongs[0] != "近期跳过曲 - Y" {
		t.Fatalf("expected only non-expired skip, got %v", u1.SkippedSongs)
	}
	if len(u1.DislikedArtists) != 3 || u1.DislikedArtists[0] != "歌手甲" || u1.DislikedArtists[1] != "歌手乙" || u1.DislikedArtists[2] != "歌手丙" {
		t.Fatalf("expected split disliked artists [歌手甲 歌手乙 歌手丙], got %v", u1.DislikedArtists)
	}

	// Ensure >64KB JSONL lines reload cleanly
	bigPath := filepath.Join(dir, "big_feedback.jsonl")
	bf, _ := os.Create(bigPath)
	_ = json.NewEncoder(bf).Encode(Event{UserID: "u_big", SongName: strings.Repeat("A", 80000), Action: ActionLike, Timestamp: now})
	_ = bf.Close()
	if _, err := NewFileStore(bigPath); err != nil {
		t.Fatalf("failed loading >64KB feedback line: %v", err)
	}
}
