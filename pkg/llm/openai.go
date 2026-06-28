package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"
)

// Client 定义 LLM 客户端接口
type Client interface {
	Chat(ctx context.Context, messages []Message, options ...Option) (string, error)
}

type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type OpenAIClient struct {
	endpoint   string
	apiKey     string
	httpClient *http.Client
	model      string
}

// requestParams 承载单次请求可覆盖的参数。
// Option 作用于「每请求」的副本而非共享的 client 实例，保证并发安全。
type requestParams struct {
	model       string
	temperature *float64
}

type Option func(*requestParams)

func WithModel(model string) Option {
	return func(p *requestParams) {
		p.model = model
	}
}

func WithTemperature(t float64) Option {
	return func(p *requestParams) {
		p.temperature = &t
	}
}

func NewOpenAIClient(endpoint, apiKey string, model string) *OpenAIClient {
	return &OpenAIClient{
		endpoint: endpoint,
		apiKey:   apiKey,
		model:    model,
		httpClient: &http.Client{
			Timeout: 180 * time.Second,
		},
	}
}

type chatRequest struct {
	Model       string    `json:"model"`
	Messages    []Message `json:"messages"`
	Temperature *float64  `json:"temperature,omitempty"`
}

type chatResponse struct {
	Choices []struct {
		Message Message `json:"message"`
	} `json:"choices"`
}

func (c *OpenAIClient) Chat(ctx context.Context, messages []Message, options ...Option) (string, error) {
	// 以 client 默认值为基准，把每个 Option 应用到请求级副本上（并发安全，不改动共享 client）
	params := requestParams{model: c.model}
	for _, opt := range options {
		opt(&params)
	}

	reqBody := chatRequest{
		Model:       params.model,
		Messages:    messages,
		Temperature: params.temperature,
	}

	jsonBody, err := json.Marshal(reqBody)
	if err != nil {
		return "", fmt.Errorf("failed to marshal request: %w", err)
	}

	// 直接使用配置的 endpoint，不再硬编码路径
	req, err := http.NewRequestWithContext(ctx, "POST", c.endpoint, bytes.NewBuffer(jsonBody))
	if err != nil {
		return "", fmt.Errorf("failed to create request: %w", err)
	}

	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+c.apiKey)

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("llm request failed: %w", err)
	}
	defer resp.Body.Close()

	body, _ := io.ReadAll(resp.Body)

	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("llm api error (status %d): %s", resp.StatusCode, string(body))
	}

	var chatResp chatResponse
	if err := json.Unmarshal(body, &chatResp); err != nil {
		return "", fmt.Errorf("failed to parse llm response: %w", err)
	}

	if len(chatResp.Choices) == 0 {
		return "", fmt.Errorf("no choices returned from llm")
	}

	return chatResp.Choices[0].Message.Content, nil
}
