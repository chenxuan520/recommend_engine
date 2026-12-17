package model

// RecommendOptions controls per-request freshness mode, diversity, dislikes, and overrides.
type RecommendOptions struct {
	Mode            string   `json:"mode,omitempty"`             // "", "refresh", "daily", "deterministic"
	Count           int      `json:"count,omitempty"`            // 0 = pipeline default; >0 overrides limit (capped at 100)
	ExploreRatio    *float64 `json:"explore_ratio,omitempty"`    // 0.0..0.5 overrides exploration slot share
	PopularityBias  *float64 `json:"popularity_bias,omitempty"`  // -1.0 (indie) .. +1.0 (hits)
	RecentPlays     []string `json:"recent_plays,omitempty"`     // recently played songs given 1.8x taste weight
	Dislikes        []string `json:"dislikes,omitempty"`         // songs to exclude and vector-repel
	DislikeArtists  []string `json:"dislike_artists,omitempty"`  // artists to exclude globally
	LanguageFilter  []string `json:"language_filter,omitempty"`  // optional allowlist e.g. ["zh", "en"]
	Seed            string   `json:"seed,omitempty"`             // explicit seed when Mode=="deterministic"
	DateOverride    string   `json:"date,omitempty"`             // optional YYYY-MM-DD for daily rotation testing
	SkipHistorySave bool     `json:"skip_history_save,omitempty"`
}
