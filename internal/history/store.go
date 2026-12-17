package history

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"
)

// Record 代表一条推荐历史记录
type Record struct {
	UserID    string `json:"user_id"`
	ItemName  string `json:"item_name"`
	Domain    string `json:"domain"` // e.g., "music", "music_daily"
	Timestamp int64  `json:"timestamp"`
	DateKey   string `json:"date_key,omitempty"` // YYYY-MM-DD，用于 daily 模式的跨日去重而不误杀当天结果
}

// Store 定义历史记录存储接口
type Store interface {
	// GetRecentHistory 获取用户在指定 domain 下最近 N 天的推荐历史
	GetRecentHistory(userID string, domain string, days int) ([]string, error)
	// GetHistoryExcludingDate 获取最近 N 天、但不包含 excludeDateKey 当天的历史记录（用于每日推荐同天幂等）
	GetHistoryExcludingDate(userID string, domain string, days int, excludeDateKey string) ([]string, error)
	// SaveHistory 保存推荐历史
	SaveHistory(userID string, domain string, items []string) error
	// SaveHistoryWithDate 保存带日期标签的推荐历史
	SaveHistoryWithDate(userID string, domain string, items []string, dateKey string) error
	// ClearUserHistory 清空指定用户在特定（或全部）domain 的推荐历史
	ClearUserHistory(userID string, domain string) error
	// Cleanup 清理超过指定天数的历史记录
	Cleanup(days int) error
}

// FileStore 基于文件的历史存储实现
type FileStore struct {
	filePath string
	mu       sync.RWMutex
	records  []Record // 内存缓存，用于快速查询
}

// NewFileStore 创建一个新的 FileStore（若文件不存在会自动创建）
func NewFileStore(filePath string) (*FileStore, error) {
	dir := filepath.Dir(filePath)
	if err := os.MkdirAll(dir, 0755); err != nil {
		return nil, fmt.Errorf("failed to create directory for history file: %w", err)
	}

	fs := &FileStore{
		filePath: filePath,
		records:  make([]Record, 0),
	}

	if err := fs.load(); err != nil {
		return nil, err
	}

	return fs, nil
}

func (s *FileStore) load() error {
	s.mu.Lock()
	defer s.mu.Unlock()

	dir := filepath.Dir(s.filePath)
	if err := os.MkdirAll(dir, 0755); err != nil {
		return fmt.Errorf("failed to create directory for history file: %w", err)
	}

	f, err := os.OpenFile(s.filePath, os.O_RDONLY|os.O_CREATE, 0644)
	if err != nil {
		return fmt.Errorf("failed to open history file: %w", err)
	}
	defer f.Close()

	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		line := scanner.Bytes()
		if len(line) == 0 {
			continue
		}

		var record Record
		if err := json.Unmarshal(line, &record); err != nil {
			continue
		}
		s.records = append(s.records, record)
	}

	if err := scanner.Err(); err != nil {
		return fmt.Errorf("failed to scan history file: %w", err)
	}

	return nil
}

func isValidDateKey(s string) bool {
	if len(s) != 10 {
		return false
	}
	_, err := time.Parse("2006-01-02", s)
	return err == nil
}

func recordDateKey(r Record) string {
	if isValidDateKey(r.DateKey) {
		return r.DateKey
	}
	return time.Unix(r.Timestamp, 0).Format("2006-01-02")
}

// GetRecentHistory 获取用户最近 N 天的历史记录 (返回 ItemName 列表)
func (s *FileStore) GetRecentHistory(userID string, domain string, days int) ([]string, error) {
	return s.GetHistoryExcludingDate(userID, domain, days, "")
}

// GetHistoryExcludingDate 获取用户最近 N 天历史，若 excludeDateKey 非空则使用基于该日期的自然日窗口 [anchor-days, anchor)（保证每日推荐全天幂等与未来日期模拟准确）。
func (s *FileStore) GetHistoryExcludingDate(userID string, domain string, days int, excludeDateKey string) ([]string, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if days <= 0 {
		return nil, nil
	}

	var result []string
	if excludeDateKey != "" && isValidDateKey(excludeDateKey) {
		anchor, _ := time.Parse("2006-01-02", excludeDateKey)
		minDateKey := anchor.AddDate(0, 0, -days).Format("2006-01-02")
		for _, r := range s.records {
			if r.UserID != userID || r.Domain != domain {
				continue
			}
			dk := recordDateKey(r)
			if dk >= minDateKey && dk < excludeDateKey {
				result = append(result, r.ItemName)
			}
		}
		return result, nil
	}

	now := time.Now().Unix()
	cutoff := now - int64(days)*24*60*60

	for _, r := range s.records {
		if r.UserID != userID || r.Domain != domain || r.Timestamp < cutoff {
			continue
		}
		if excludeDateKey != "" && recordDateKey(r) >= excludeDateKey {
			continue
		}
		result = append(result, r.ItemName)
	}

	return result, nil
}

// SaveHistory 保存新的推荐历史到文件和内存
func (s *FileStore) SaveHistory(userID string, domain string, items []string) error {
	return s.SaveHistoryWithDate(userID, domain, items, time.Now().Format("2006-01-02"))
}

// SaveHistoryWithDate 保存带 dateKey 的推荐历史，并对同一 dateKey 下已存条目去重避免膨胀。
func (s *FileStore) SaveHistoryWithDate(userID string, domain string, items []string, dateKey string) error {
	if len(items) == 0 {
		return nil
	}
	if !isValidDateKey(dateKey) {
		dateKey = time.Now().Format("2006-01-02")
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	existingToday := make(map[string]struct{})
	for _, r := range s.records {
		if r.UserID == userID && r.Domain == domain && recordDateKey(r) == dateKey {
			existingToday[r.ItemName] = struct{}{}
		}
	}

	toWrite := make([]string, 0, len(items))
	for _, it := range items {
		if it == "" {
			continue
		}
		if _, dup := existingToday[it]; !dup {
			existingToday[it] = struct{}{}
			toWrite = append(toWrite, it)
		}
	}
	if len(toWrite) == 0 {
		return nil
	}

	dir := filepath.Dir(s.filePath)
	if err := os.MkdirAll(dir, 0755); err != nil {
		return fmt.Errorf("failed to create directory for history file: %w", err)
	}

	f, err := os.OpenFile(s.filePath, os.O_APPEND|os.O_WRONLY|os.O_CREATE, 0644)
	if err != nil {
		return fmt.Errorf("failed to open history file for appending: %w", err)
	}
	defer f.Close()

	now := time.Now().Unix()
	encoder := json.NewEncoder(f)

	for _, item := range toWrite {
		record := Record{
			UserID:    userID,
			ItemName:  item,
			Domain:    domain,
			Timestamp: now,
			DateKey:   dateKey,
		}
		if err := encoder.Encode(record); err != nil {
			return fmt.Errorf("failed to write history record: %w", err)
		}
		s.records = append(s.records, record)
	}

	return nil
}

// ClearUserHistory 清空指定用户在特定 domain（若为空则清空该用户全部 domain）的历史记录
func (s *FileStore) ClearUserHistory(userID string, domain string) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	newRecords := make([]Record, 0, len(s.records))
	changed := false
	for _, r := range s.records {
		if r.UserID == userID && (domain == "" || r.Domain == domain) {
			changed = true
			continue
		}
		newRecords = append(newRecords, r)
	}
	if !changed {
		return nil
	}
	return s.rewriteLocked(newRecords)
}

// Cleanup 清理超过指定天数的历史记录
func (s *FileStore) Cleanup(days int) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	now := time.Now().Unix()
	cutoff := now - int64(days)*24*60*60

	var newRecords []Record
	for _, r := range s.records {
		if r.Timestamp >= cutoff {
			newRecords = append(newRecords, r)
		}
	}

	if len(newRecords) == len(s.records) {
		return nil
	}
	return s.rewriteLocked(newRecords)
}

func (s *FileStore) rewriteLocked(newRecords []Record) error {
	dir := filepath.Dir(s.filePath)
	if err := os.MkdirAll(dir, 0755); err != nil {
		return fmt.Errorf("failed to create directory for history file: %w", err)
	}
	tmp, err := os.CreateTemp(dir, ".history-*.tmp")
	if err != nil {
		return fmt.Errorf("failed to create temp history file: %w", err)
	}
	tmpName := tmp.Name()
	cleanupTmp := func() {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
	}

	encoder := json.NewEncoder(tmp)
	for _, r := range newRecords {
		if err := encoder.Encode(r); err != nil {
			cleanupTmp()
			return fmt.Errorf("failed to write record during rewrite: %w", err)
		}
	}
	if err := tmp.Sync(); err != nil {
		cleanupTmp()
		return fmt.Errorf("failed to sync temp history file: %w", err)
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return fmt.Errorf("failed to close temp history file: %w", err)
	}
	if err := os.Chmod(tmpName, 0644); err != nil {
		_ = os.Remove(tmpName)
		return fmt.Errorf("failed to chmod temp history file: %w", err)
	}
	if err := os.Rename(tmpName, s.filePath); err != nil {
		_ = os.Remove(tmpName)
		return fmt.Errorf("failed to replace history file: %w", err)
	}
	s.records = newRecords
	return nil
}
