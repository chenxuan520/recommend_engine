package main

import (
	"flag"
	"log"
	"os"

	"gopkg.in/yaml.v3"
)

// LLMGlobalConfig 对应 configs/llm.yaml
type LLMGlobalConfig struct {
	LLMs map[string]struct {
		ChatEndpoint string `yaml:"chat_endpoint"`
		APIKey       string `yaml:"api_key"`
		Model        string `yaml:"model"`
	} `yaml:"llms"`
}

// ServerConfig 对应 configs/server.yaml
type ServerConfig struct {
	Server struct {
		Port  string `yaml:"port"`
		Debug bool   `yaml:"debug"`
	} `yaml:"server"`
	Paths struct {
		Users     string `yaml:"users"`
		Pipelines string `yaml:"pipelines"`
		LLM       string `yaml:"llm"`
		History   string `yaml:"history"`
		Feedback  string `yaml:"feedback"`
	} `yaml:"paths"`
}

func loadLLMConfig(path string) (*LLMGlobalConfig, error) {
	if path == "" {
		return &LLMGlobalConfig{}, nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return &LLMGlobalConfig{}, nil
		}
		return nil, err
	}
	var cfg LLMGlobalConfig
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		return nil, err
	}
	return &cfg, nil
}

func loadServerConfig(path string) (*ServerConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var cfg ServerConfig
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		return nil, err
	}
	return &cfg, nil
}

// InitServerConfig 初始化服务器配置，优先级：命令行参数 > 配置文件 > 默认值
func InitServerConfig() *ServerConfig {
	configPath := flag.String("config", "configs/server.yaml", "Path to server config file")
	portFlag := flag.String("port", "", "Server port")
	debugFlag := flag.Bool("debug", false, "Enable debug logging")
	userConfigPathFlag := flag.String("users", "", "Path to users.yaml")
	pipelineConfigPathFlag := flag.String("pipelines", "", "Path to pipelines JSON")
	llmConfigPathFlag := flag.String("llm", "", "Path to llm.yaml")
	historyPathFlag := flag.String("history", "", "Path to history.jsonl")
	feedbackPathFlag := flag.String("feedback", "", "Path to feedback.jsonl")
	flag.Parse()

	serverCfg := &ServerConfig{}
	serverCfg.Server.Port = "8080"
	serverCfg.Server.Debug = false
	serverCfg.Paths.Users = "configs/users.yaml"
	serverCfg.Paths.Pipelines = "configs/pipelines_v2.json"
	serverCfg.Paths.LLM = "configs/llm.yaml"
	serverCfg.Paths.History = "data/history.jsonl"
	serverCfg.Paths.Feedback = "data/feedback.jsonl"

	if loadedCfg, err := loadServerConfig(*configPath); err == nil {
		if loadedCfg.Server.Port != "" {
			serverCfg.Server.Port = loadedCfg.Server.Port
		}
		if loadedCfg.Server.Debug {
			serverCfg.Server.Debug = true
		}
		if loadedCfg.Paths.Users != "" {
			serverCfg.Paths.Users = loadedCfg.Paths.Users
		}
		if loadedCfg.Paths.Pipelines != "" {
			serverCfg.Paths.Pipelines = loadedCfg.Paths.Pipelines
		}
		if loadedCfg.Paths.LLM != "" {
			serverCfg.Paths.LLM = loadedCfg.Paths.LLM
		}
		if loadedCfg.Paths.History != "" {
			serverCfg.Paths.History = loadedCfg.Paths.History
		}
		if loadedCfg.Paths.Feedback != "" {
			serverCfg.Paths.Feedback = loadedCfg.Paths.Feedback
		}
	} else {
		log.Printf("Info: Could not load config file '%s': %v. Using defaults or flags.", *configPath, err)
	}

	if *portFlag != "" {
		serverCfg.Server.Port = *portFlag
	}
	if *debugFlag {
		serverCfg.Server.Debug = true
	}
	if *userConfigPathFlag != "" {
		serverCfg.Paths.Users = *userConfigPathFlag
	}
	if *pipelineConfigPathFlag != "" {
		serverCfg.Paths.Pipelines = *pipelineConfigPathFlag
	}
	if *llmConfigPathFlag != "" {
		serverCfg.Paths.LLM = *llmConfigPathFlag
	}
	if *historyPathFlag != "" {
		serverCfg.Paths.History = *historyPathFlag
	}
	if *feedbackPathFlag != "" {
		serverCfg.Paths.Feedback = *feedbackPathFlag
	}

	return serverCfg
}
