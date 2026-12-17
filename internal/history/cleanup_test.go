package history

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestCleanup(t *testing.T) {
	// 1. 创建临时文件
	tmpDir := t.TempDir()
	filePath := filepath.Join(tmpDir, "test_history.jsonl")

	// 2. 准备数据：包含过期和未过期的数据
	now := time.Now().Unix()
	records := []Record{
		{UserID: "u1", ItemName: "old_item", Domain: "music", Timestamp: now - 8*24*3600}, // 8 days ago (expired)
		{UserID: "u1", ItemName: "new_item", Domain: "music", Timestamp: now - 1*24*3600}, // 1 day ago (kept)
		{UserID: "u2", ItemName: "just_expired", Domain: "video", Timestamp: now - 7*24*3600 - 100}, // > 7 days (expired)
		{UserID: "u2", ItemName: "just_kept", Domain: "video", Timestamp: now - 7*24*3600 + 100}, // < 7 days (kept)
	}

	f, err := os.Create(filePath)
	if err != nil {
		t.Fatalf("failed to create temp file: %v", err)
	}
	encoder := json.NewEncoder(f)
	for _, r := range records {
		if err := encoder.Encode(r); err != nil {
			t.Fatalf("failed to write record: %v", err)
		}
	}
	f.Close()

	// 3. 初始化 Store
	store, err := NewFileStore(filePath)
	if err != nil {
		t.Fatalf("failed to new file store: %v", err)
	}

	// 4. 执行清理 (保留 7 天)
	if err := store.Cleanup(7); err != nil {
		t.Fatalf("Cleanup failed: %v", err)
	}

	// 5. 验证内存数据
	// 我们期望剩下 2 条记录
	expectedCount := 2
	// Access private field for testing? No, use GetRecentHistory or check file content.
	// But GetRecentHistory filters by user/domain/time.
	// Since we are in the same package `history`, we can access private fields `records`.
	if len(store.records) != expectedCount {
		t.Errorf("expected %d records, got %d", expectedCount, len(store.records))
	}

	for _, r := range store.records {
		if r.ItemName == "old_item" || r.ItemName == "just_expired" {
			t.Errorf("found expired item: %s", r.ItemName)
		}
	}

	// 6. 验证文件持久化
	// 重新加载 Store
	store2, err := NewFileStore(filePath)
	if err != nil {
		t.Fatalf("failed to reload file store: %v", err)
	}
	if len(store2.records) != expectedCount {
		t.Errorf("expected %d records after reload, got %d", expectedCount, len(store2.records))
	}
}

func TestHistoryCalendarDayWindowLargeLinesAndAtomicRewrite(t *testing.T) {
	dir := t.TempDir()
	filePath := filepath.Join(dir, "hist.jsonl")

	// Write a >64KB line (alongside old dated records) to ensure scanner handles >64KB lines and future date overrides
	veryLongTitle := strings.Repeat("长歌名_", 12000) // >80KB UTF-8
	f, err := os.Create(filePath)
	if err != nil {
		t.Fatal(err)
	}
	enc := json.NewEncoder(f)
	// Record 10 days before 2099-06-15 -> should be included for anchor=2099-06-15 (within 14 calendar days regardless of wall-clock Now)
	_ = enc.Encode(Record{UserID: "u1", ItemName: "future_anchor_in_window", Domain: "music_daily", Timestamp: 1, DateKey: "2099-06-05"})
	// Record 20 days before 2099-06-15 -> outside 14-day window
	_ = enc.Encode(Record{UserID: "u1", ItemName: "future_anchor_out_window", Domain: "music_daily", Timestamp: 1, DateKey: "2099-05-26"})
	// Same-day record -> excluded for same-day anchor 2099-06-15
	_ = enc.Encode(Record{UserID: "u1", ItemName: "future_anchor_same_day", Domain: "music_daily", Timestamp: 1, DateKey: "2099-06-15"})
	// Legacy large line
	_ = enc.Encode(Record{UserID: "u_big", ItemName: veryLongTitle, Domain: "music", Timestamp: time.Now().Unix(), DateKey: time.Now().Format("2006-01-02")})
	_ = f.Close()

	store, err := NewFileStore(filePath)
	if err != nil {
		t.Fatalf("NewFileStore failed on >64KB line: %v", err)
	}

	got, err := store.GetHistoryExcludingDate("u1", "music_daily", 14, "2099-06-15")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0] != "future_anchor_in_window" {
		t.Fatalf("unexpected calendar-day window history: %v", got)
	}

	if err := store.ClearUserHistory("u_big", "music"); err != nil {
		t.Fatalf("atomic ClearUserHistory failed: %v", err)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), ".history-") {
			t.Fatalf("stray temp file left behind: %s", e.Name())
		}
	}
}
